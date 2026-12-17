"""
Part G (Gate Non-Vacuity Check), Part A3 (Pre-Registered GCN Ablation + Over-Smoothing Diagnostics),
Part P7 (Sliding-Window Learning Curve), and Part P6 (Symmetric N=24 Tuning Sensitivity).

Strict constraints:
- Never modifies `selection_lock.json`, `analysis_plan.json`, or any v1 result.
- Writes new outputs strictly to `results/a3/` and `results/inference_v2/`.
- Test results are labeled "descriptive/confirmatory, not used for selection".
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import warnings

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.benchmark_baselines import HORIZONS, compute_metrics
from src.equal_protocol import (
    GLOBAL_CONTEXT_COLS,
    _eval_and_format_predictions,
    _summarize_metrics,
    _tab_predict_single,
    build_6cam_engineered_table,
    fit_transform_context_scaler,
    get_xgb_6cam_feature_cols,
)
from src.inference_v2 import _compute_pair_stats, classify_verdict_v2
from src.model_selection import (
    _resolve_interim_path,
    _resolve_processed_dir,
    _slice_by_dates,
    generate_expanding_blocked_folds,
    load_train_val_only,
)
from src.stage2_5_ablation import get_ablation_feature_sets
from src.stage2_6_evaluation import CLEAN_DATES
from src.stage2_8_spatial_models import (
    CALENDAR_COLS,
    CAMERA_NODE_COLS,
    SpatialGCNGRU,
    build_correlation_adjacency,
    build_intraday_node_tensors,
    fit_transform_node_scaler,
    set_seed,
)
from src.stage2_9_temporal_ablation import TemporalOnlyGRU
from src.statistical_inference import holm_bonferroni
from src.utils import load_config

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"
DEFAULT_V2_PLAN_PATH = PROJECT_ROOT / "analysis_plan_v2.json"


# Physical approach-block edges documented in README.md:71-75 (Cam 1-2=App1, Cam 3-4=App2, Cam 5-6=App3).
# Zero cross-approach topology exists in the repository; no cross-approach edges are invented.
PHYSICAL_APPROACH_PAIRS_0IDX: List[Tuple[int, int]] = [(0, 1), (2, 3), (4, 5)]


def normalize_symmetric_adj(adj_raw: np.ndarray) -> np.ndarray:
    """Apply symmetric normalization D^{-1/2} A D^{-1/2}."""
    arr = np.asarray(adj_raw, dtype=np.float32)
    deg = arr.sum(axis=1)
    d_inv_sqrt = np.zeros_like(deg, dtype=np.float32)
    pos = deg > 0
    d_inv_sqrt[pos] = np.power(deg[pos], -0.5)
    return (d_inv_sqrt[:, None] * arr) * d_inv_sqrt[None, :]


def build_a3_static_adjacency(
    adj_type: str,
    df_interim_subset: Optional[pd.DataFrame] = None,
    q_cam_cols: Optional[List[str]] = None,
) -> np.ndarray:
    """Construct 6x6 normalized adjacency matrix for fixed A3 variants."""
    n = 6
    if adj_type == "identity":
        return np.eye(n, dtype=np.float32)
    if adj_type == "physical_block":
        a = np.eye(n, dtype=np.float32)
        for u, v in PHYSICAL_APPROACH_PAIRS_0IDX:
            a[u, v] = 1.0
            a[v, u] = 1.0
        return normalize_symmetric_adj(a)
    if adj_type == "uniform_fc":
        return normalize_symmetric_adj(np.ones((n, n), dtype=np.float32))
    if adj_type == "corr_clipped":
        assert df_interim_subset is not None and q_cam_cols is not None
        _, adj_df = build_correlation_adjacency(df_interim_subset, q_cam_cols, corr_threshold=0.0)
        return adj_df.to_numpy(dtype=np.float32)
    if adj_type == "learned":
        return np.eye(n, dtype=np.float32)
    raise ValueError(f"Unknown adj_type: {adj_type}")


class AblationGCNGRUNet(nn.Module):
    """Unified single-factor A3 Graph/GRU architecture on 68 matched features.

    Supports:
    - arch_type: "gcn_gru" or "gru_only"
    - n_gcn_layers: 1, 2, or 3
    - use_residual: False or True (h = GCN(x) + W x)
    - adj_type: "corr_clipped", "identity", "physical_block", "uniform_fc", or "learned"
    """

    def __init__(
        self,
        arch_type: str = "gcn_gru",
        n_gcn_layers: int = 1,
        use_residual: bool = False,
        adj_type: str = "corr_clipped",
        adj_norm: Optional[np.ndarray] = None,
        num_nodes: int = 6,
        in_features: int = 2,
        node_hidden: int = 16,
        rnn_hidden: int = 48,
        ctx_dim: int = 8,
        out_horizons: int = 4,
        dropout: float = 0.1,
        learned_l1_weight: float = 1e-3,
    ) -> None:
        super().__init__()
        self.arch_type = arch_type
        self.n_gcn_layers = int(n_gcn_layers)
        self.use_residual = bool(use_residual)
        self.adj_type = adj_type
        self.num_nodes = num_nodes
        self.learned_l1_weight = float(learned_l1_weight)

        if adj_norm is not None:
            self.register_buffer("adj", torch.tensor(adj_norm, dtype=torch.float32))
        else:
            self.register_buffer("adj", torch.eye(num_nodes, dtype=torch.float32))

        if adj_type == "learned":
            # Initialize near identity: sigmoid(-6.0) ~= 0.0025 off-diagonal
            self.adj_param = nn.Parameter(torch.full((num_nodes, num_nodes), -6.0, dtype=torch.float32))
            self.register_buffer("eye_mask", torch.eye(num_nodes, dtype=torch.float32))

        self.gcn_layers = nn.ModuleList()
        self.res_projs = nn.ModuleList()
        for l_idx in range(self.n_gcn_layers):
            d_in = in_features if l_idx == 0 else node_hidden
            self.gcn_layers.append(nn.Linear(d_in, node_hidden))
            if self.use_residual:
                self.res_projs.append(nn.Linear(d_in, node_hidden, bias=False))

        self.act = nn.ReLU()
        self.drop = nn.Dropout(dropout)
        rnn_in = num_nodes * node_hidden + ctx_dim
        self.rnn = nn.GRU(input_size=rnn_in, hidden_size=rnn_hidden, num_layers=1, batch_first=True)
        self.head = nn.Linear(rnn_hidden + ctx_dim, out_horizons)

    def get_effective_adj(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (V x V normalized adjacency, off-diagonal L1 penalty)."""
        if self.adj_type != "learned":
            return self.adj, torch.zeros((), dtype=torch.float32, device=self.adj.device)
        sym = 0.5 * (self.adj_param + self.adj_param.T)
        off_mask = 1.0 - self.eye_mask
        a_off = torch.sigmoid(sym) * off_mask
        a_raw = a_off + self.eye_mask
        deg = a_raw.sum(dim=1).clamp(min=1e-6)
        d_inv = deg.pow(-0.5)
        adj_norm = (d_inv.unsqueeze(1) * a_raw) * d_inv.unsqueeze(0)
        l1_pen = self.learned_l1_weight * a_off.abs().sum()
        return adj_norm, l1_pen

    def forward_with_diagnostics(
        self, x_seq: torch.Tensor, x_ctx: torch.Tensor
    ) -> Tuple[torch.Tensor, List[torch.Tensor], torch.Tensor, torch.Tensor]:
        b, t_len, v, f = x_seq.shape
        h = x_seq.reshape(b * t_len, v, f)
        adj_eff, l1_pen = self.get_effective_adj()
        layer_embeds: List[torch.Tensor] = []

        for l_idx in range(self.n_gcn_layers):
            h_in_l = h
            h_msg = torch.matmul(adj_eff, h_in_l) if self.arch_type == "gcn_gru" else h_in_l
            out = self.gcn_layers[l_idx](h_msg)
            if self.use_residual:
                out = out + self.res_projs[l_idx](h_in_l)
            h_act = self.act(out)
            layer_embeds.append(h_act)
            h = self.drop(h_act)

        h_node_seq = h.reshape(b, t_len, v * self.gcn_layers[-1].out_features)
        ctx_seq = x_ctx.unsqueeze(1).expand(b, t_len, x_ctx.shape[-1])
        h_rnn_in = torch.cat([h_node_seq, ctx_seq], dim=-1)
        rnn_out, _ = self.rnn(h_rnn_in)
        h_last = self.drop(rnn_out[:, -1, :])
        preds = self.head(torch.cat([h_last, x_ctx], dim=-1))
        return preds, layer_embeds, adj_eff, l1_pen

    def forward(self, x_seq: torch.Tensor, x_ctx: torch.Tensor) -> torch.Tensor:
        preds, _, _, _ = self.forward_with_diagnostics(x_seq, x_ctx)
        return preds


def compute_oversmoothing_stats(
    h_act: torch.Tensor,
    adj_eff: torch.Tensor,
) -> Dict[str, float]:
    """Compute across-node variance, Dirichlet energy, and pairwise cosine similarity on (M, V, D)."""
    with torch.no_grad():
        h = h_act.detach().to(torch.float32)  # (M, V, D)
        m_cnt, v_cnt, d_cnt = h.shape
        h_mean = h.mean(dim=1, keepdim=True)
        diff_centroid = h - h_mean
        # Mean over samples/steps of (1/V) * sum_v ||h_v - h_bar||^2
        across_node_var = float((diff_centroid.pow(2).sum(dim=-1).mean(dim=-1)).mean().item())
        across_node_var_per_dim = across_node_var / float(d_cnt)

        # Complete-graph Dirichlet energy: (1 / (V*(V-1))) * sum_{i!=j} ||h_i - h_j||^2
        # Algebraically equals (2*V/(V-1)) * across_node_var
        dirichlet_complete = float((2.0 * v_cnt / max(v_cnt - 1, 1)) * across_node_var)

        # Adjacency-weighted Dirichlet energy: (1/V) * tr(H^T (I - A_hat) H)
        eye_v = torch.eye(v_cnt, device=h.device, dtype=h.dtype)
        lap = eye_v - adj_eff.detach().to(h.device, h.dtype)
        lh = torch.einsum("ij,mjk->mik", lap, h)
        dirichlet_adj = float(((h * lh).sum(dim=(1, 2)) / float(v_cnt)).mean().item())

        # Mean pairwise cosine similarity across all V*(V-1)/2 pairs
        norms = h.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        h_norm = h / norms
        cos_mat = torch.bmm(h_norm, h_norm.transpose(1, 2))  # (M, V, V)
        triu_idx = torch.triu_indices(v_cnt, v_cnt, offset=1, device=h.device)
        pair_cos = cos_mat[:, triu_idx[0], triu_idx[1]]
        mean_cosine_sim = float(pair_cos.mean().item())

    return {
        "n_node_timesteps": int(m_cnt),
        "across_node_var": across_node_var,
        "across_node_var_per_dim": across_node_var_per_dim,
        "dirichlet_energy_complete": dirichlet_complete,
        "dirichlet_energy_adj": dirichlet_adj,
        "mean_node_cosine_sim": mean_cosine_sim,
    }


def run_gate_non_vacuity(
    config_path: Path = DEFAULT_CONFIG_PATH,
    append_to_audit: bool = False,
) -> Dict[str, Any]:
    """Part G: Verify GCN layer execution, non-zero gradients, linear equivalence at I, and I->corr delta."""
    cfg = load_config(str(config_path))
    tv_df, df_interim_tv, _ = load_train_val_only(cfg)
    tr_df = pd.read_parquet(_resolve_processed_dir(cfg) / cfg["data"]["train_filename"]).sort_index()
    tr_dates = set(tr_df.index.normalize().unique())
    q_cam_cols = [q for q, _ in CAMERA_NODE_COLS]

    X_tr = build_intraday_node_tensors(df_interim_tv, tr_df.index, CAMERA_NODE_COLS, 5)
    X_tr_s, _, _, _, _ = fit_transform_node_scaler(X_tr, X_tr[:8], X_tr[:8])
    feat_6cam_tv = build_6cam_engineered_table(df_interim_tv, tr_df.index)
    ctx_tr_s, _ = fit_transform_context_scaler(
        feat_6cam_tv.loc[tr_df.index, GLOBAL_CONTEXT_COLS].to_numpy(np.float32),
        feat_6cam_tv.loc[tr_df.index, GLOBAL_CONTEXT_COLS].to_numpy(np.float32),
    )
    _, adj_corr_df = build_correlation_adjacency(
        df_interim_tv[df_interim_tv.index.normalize().isin(tr_dates)], q_cam_cols, 0.0
    )
    adj_corr = adj_corr_df.to_numpy(np.float32)
    eye_adj = np.eye(6, dtype=np.float32)

    bx = torch.tensor(X_tr_s[:64], dtype=torch.float32)
    bcal = torch.tensor(tr_df[CALENDAR_COLS].to_numpy(np.float32)[:64], dtype=torch.float32)
    bctx = torch.tensor(ctx_tr_s[:64], dtype=torch.float32)
    by = torch.tensor(tr_df[HORIZONS].to_numpy(np.float32)[:64], dtype=torch.float32)

    # 1. Native Stage 2.8/2.9 sanity-gate check
    set_seed(42)
    m_gru_native = TemporalOnlyGRU(num_nodes=6, node_hidden=16, gru_hidden=32, dropout=0.2)
    set_seed(42)
    m_gcn_eye_native = SpatialGCNGRU(adj_norm=eye_adj, gcn_hidden=16, gru_hidden=32, dropout=0.2)

    hook_calls = {"count": 0}

    def _count_hook(_mod: nn.Module, _inp: Any, _out: Any) -> None:
        hook_calls["count"] += 1

    handle = m_gcn_eye_native.gcn_lin.register_forward_hook(_count_hook)
    m_gru_native.eval()
    m_gcn_eye_native.eval()
    with torch.no_grad():
        p_gru = m_gru_native(bx, bcal)
        p_gcn_eye = m_gcn_eye_native(bx, bcal)
    handle.remove()
    with torch.no_grad():
        lin_gru = m_gru_native.node_proj(bx.reshape(-1, 6, 2))
        lin_gcn_eye = m_gcn_eye_native.gcn_lin(torch.matmul(m_gcn_eye_native.adj, bx.reshape(-1, 6, 2)))

    # Check gradients on GCN layer during training backward pass
    m_gcn_eye_native.train()
    handle2 = m_gcn_eye_native.gcn_lin.register_forward_hook(_count_hook)
    loss_eye = nn.L1Loss()(m_gcn_eye_native(bx, bcal), by)
    loss_eye.backward()
    handle2.remove()
    gcn_w_grad = float(m_gcn_eye_native.gcn_lin.weight.grad.norm().item())
    gcn_b_grad = float(m_gcn_eye_native.gcn_lin.bias.grad.norm().item())

    # Swapping I -> corr_clipped on identical initialized weights & fixed batch
    set_seed(42)
    m_gcn_corr_native = SpatialGCNGRU(adj_norm=adj_corr, gcn_hidden=16, gru_hidden=32, dropout=0.2)
    m_gcn_corr_native.eval()
    with torch.no_grad():
        p_gcn_corr = m_gcn_corr_native(bx, bcal)
    native_swap_mean_abs = float(torch.abs(p_gcn_corr - p_gcn_eye).mean().item())
    native_swap_max_abs = float(torch.abs(p_gcn_corr - p_gcn_eye).max().item())

    # 2. Also verify AblationGCNGRUNet (68 matched features) non-vacuity
    set_seed(42)
    m_ab_gru = AblationGCNGRUNet(arch_type="gru_only", n_gcn_layers=1, use_residual=False, adj_type="identity")
    set_seed(42)
    m_ab_eye = AblationGCNGRUNet(arch_type="gcn_gru", n_gcn_layers=1, use_residual=False, adj_type="identity", adj_norm=eye_adj)
    set_seed(42)
    m_ab_corr = AblationGCNGRUNet(arch_type="gcn_gru", n_gcn_layers=1, use_residual=False, adj_type="corr_clipped", adj_norm=adj_corr)
    ab_hooks = {"count": 0}
    h_ab = m_ab_eye.gcn_layers[0].register_forward_hook(lambda _m, _i, _o: ab_hooks.__setitem__("count", ab_hooks["count"] + 1))
    m_ab_gru.eval()
    m_ab_eye.eval()
    m_ab_corr.eval()
    with torch.no_grad():
        pa_gru = m_ab_gru(bx, bctx)
        pa_eye = m_ab_eye(bx, bctx)
        pa_corr = m_ab_corr(bx, bctx)
    h_ab.remove()
    m_ab_corr.train()
    nn.L1Loss()(m_ab_corr(bx, bctx), by).backward()
    ab_gcn_grad = float(m_ab_corr.gcn_layers[0].weight.grad.norm().item())

    result = {
        "native_gcn_forward_hook_calls": int(hook_calls["count"]),
        "native_gcn_weight_grad_norm": gcn_w_grad,
        "native_gcn_bias_grad_norm": gcn_b_grad,
        "native_lin_eq_max_abs_diff_at_I": float(torch.abs(lin_gcn_eye - lin_gru).max().item()),
        "native_pred_max_abs_diff_at_I": float(torch.abs(p_gcn_eye - p_gru).max().item()),
        "native_swap_I_to_corr_mean_abs_delta": native_swap_mean_abs,
        "native_swap_I_to_corr_max_abs_delta": native_swap_max_abs,
        "matched_ablation_forward_hook_calls": int(ab_hooks["count"]),
        "matched_ablation_pred_max_abs_diff_at_I": float(torch.abs(pa_eye - pa_gru).max().item()),
        "matched_ablation_gcn_weight_grad_norm": ab_gcn_grad,
        "matched_ablation_swap_I_to_corr_mean_abs_delta": float(torch.abs(pa_corr - pa_eye).mean().item()),
        "matched_ablation_swap_I_to_corr_max_abs_delta": float(torch.abs(pa_corr - pa_eye).max().item()),
    }

    assert result["native_gcn_forward_hook_calls"] == 2
    assert result["native_gcn_weight_grad_norm"] > 1e-6
    assert result["native_gcn_bias_grad_norm"] > 1e-6
    assert result["native_lin_eq_max_abs_diff_at_I"] < 1e-6
    assert result["native_pred_max_abs_diff_at_I"] < 1e-6
    assert result["native_swap_I_to_corr_mean_abs_delta"] > 1e-4
    assert result["matched_ablation_forward_hook_calls"] == 1
    assert result["matched_ablation_pred_max_abs_diff_at_I"] < 1e-6
    assert result["matched_ablation_gcn_weight_grad_norm"] > 1e-6
    assert result["matched_ablation_swap_I_to_corr_mean_abs_delta"] > 1e-4
    result["non_vacuity_gate_passed"] = True

    print("\n=== PART G: GCN SANITY GATE NON-VACUITY VERIFICATION ===")
    print(json.dumps(result, indent=2))

    if append_to_audit:
        audit_path = PROJECT_ROOT / "COMPARISON_AUDIT.md"
        existing = audit_path.read_text(encoding="utf-8")
        marker = "## 4. Part G: Gate Non-Vacuity Verification"
        block = (
            f"\n\n{marker}\n\n"
            f"Verified on canonical Train batch (`B=64, T=5, V=6, F=2`) across both native `SpatialGCNGRU` and matched `AblationGCNGRUNet`:\n\n"
            f"- **Forward hook execution:** `SpatialGCNGRU.gcn_lin` executed `{result['native_gcn_forward_hook_calls']}` times (eval + train); `AblationGCNGRUNet.gcn_layers[0]` executed `{result['matched_ablation_forward_hook_calls']}` time on eval.\n"
            f"- **Non-zero gradients after `loss.backward()`:** `native_gcn_weight_grad_norm = {result['native_gcn_weight_grad_norm']:.6f}`, `native_gcn_bias_grad_norm = {result['native_gcn_bias_grad_norm']:.6f}`, `matched_ablation_gcn_weight_grad_norm = {result['matched_ablation_gcn_weight_grad_norm']:.6f}`.\n"
            f"- **Per-node linear equivalence under $A = I_6$:** `max |gcn_lin(I @ x) - node_proj(x)| = {result['native_lin_eq_max_abs_diff_at_I']:.2e}`, `max |pred_gcn(I) - pred_gru| = {result['native_pred_max_abs_diff_at_I']:.2e}` (native) and `{result['matched_ablation_pred_max_abs_diff_at_I']:.2e}` (matched). Hence the `0.0` Step 2 gate delta holds for a structural algebraic reason ($I_6 X = X$), not because GCN was bypassed.\n"
            f"- **Non-trivial prediction change when swapping $I_6 \\to \\hat{{A}}_{{\\text{{corr}}}}$:** fixed-batch `mean |Delta y_hat| = {result['native_swap_I_to_corr_mean_abs_delta']:.6f}` (`max = {result['native_swap_I_to_corr_max_abs_delta']:.6f}`) for native, and `{result['matched_ablation_swap_I_to_corr_mean_abs_delta']:.6f}` (`max = {result['matched_ablation_swap_I_to_corr_max_abs_delta']:.6f}`) for matched.\n"
            f"- **Physical Approach-Block Topology Check:** Documented intersection schema in `README.md:71-75` maps `Cam 1-2 -> Approach 1`, `Cam 3-4 -> Approach 2`, `Cam 5-6 -> Approach 3`; zero cross-approach topology file or diagram exists in the repository.\n"
        )
        if marker in existing:
            existing = existing[: existing.index(marker)].rstrip()
        audit_path.write_text(existing + block, encoding="utf-8")

    return result


def _run_a3_worker(job: Dict[str, Any]) -> Dict[str, Any]:
    """Fixed-epoch trainer + Test over-smoothing diagnostics extractor for one A3 fit."""
    torch.set_num_threads(1)
    spec = job["spec"]
    hp = job["hp"]
    seed = int(job["seed"])
    set_seed(seed)

    X_tr_s, _, X_ev_s, _, _ = fit_transform_node_scaler(job["X_tr"], job["X_ev"], job["X_ev"])
    ctx_tr_s, ctx_ev_s = fit_transform_context_scaler(job["ctx_tr"], job["ctx_ev"])

    model = AblationGCNGRUNet(
        arch_type=spec["arch_type"],
        n_gcn_layers=int(spec["n_gcn_layers"]),
        use_residual=bool(spec["use_residual"]),
        adj_type=spec["adj_type"],
        adj_norm=job["adj_norm"],
        node_hidden=int(hp["node_hidden"]),
        rnn_hidden=int(hp["rnn_hidden"]),
        ctx_dim=ctx_tr_s.shape[1],
        dropout=float(hp["dropout"]),
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(hp["learning_rate"]), weight_decay=float(hp["weight_decay"])
    )
    criterion = nn.L1Loss()
    loader = DataLoader(
        TensorDataset(
            torch.tensor(X_tr_s, dtype=torch.float32),
            torch.tensor(ctx_tr_s, dtype=torch.float32),
            torch.tensor(job["y_tr"], dtype=torch.float32),
        ),
        batch_size=int(hp["batch_size"]),
        shuffle=True,
    )

    for _ in range(int(job["fixed_epochs"])):
        model.train()
        for bx, bc, by in loader:
            optimizer.zero_grad()
            preds, _, _, l1_pen = model.forward_with_diagnostics(bx, bc)
            loss = criterion(preds, by) + l1_pen
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        preds_t, layer_embeds, adj_eff, _ = model.forward_with_diagnostics(
            torch.tensor(X_ev_s, dtype=torch.float32),
            torch.tensor(ctx_ev_s, dtype=torch.float32),
        )
        preds = preds_t.numpy()
        layer_diag = []
        if job.get("collect_diagnostics", False):
            for l_idx, emb in enumerate(layer_embeds, start=1):
                st = compute_oversmoothing_stats(emb, adj_eff)
                st["layer_idx"] = int(l_idx)
                st["is_final_layer"] = bool(l_idx == len(layer_embeds))
                layer_diag.append(st)
        adj_learned = adj_eff.numpy() if spec["adj_type"] == "learned" and job.get("collect_diagnostics", False) else None

    return {
        "job_key": job["job_key"],
        "fold_id": job["fold_id"],
        "variant": job["variant"],
        "seed": seed,
        "preds": preds,
        "layer_diag": layer_diag,
        "adj_learned": adj_learned,
    }


def run_a3_ablation(
    plan_path: Path = DEFAULT_V2_PLAN_PATH,
    config_path: Path = DEFAULT_CONFIG_PATH,
    max_workers: int = 4,
    out_dir: Optional[Path] = None,
) -> Dict[str, pd.DataFrame]:
    """Run Part A3 single-factor GCN ablation under Protocol X fixed base config + Holm inference."""
    cfg = load_config(str(config_path))
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    a3_cfg = plan["a3_ablation"]
    base_hp = a3_cfg["fixed_base_hp"]
    fixed_epochs = int(a3_cfg["fixed_epochs"])
    seeds = [int(s) for s in plan["seeds"]]
    variants: Dict[str, Dict[str, Any]] = a3_cfg["variants"]

    res_dir = out_dir or (PROJECT_ROOT / "results" / "a3")
    res_dir.mkdir(parents=True, exist_ok=True)

    print("\n=== PART A3: PHYSICAL APPROACH-BLOCK ADJACENCY EDGE LIST ===")
    print("Source: README.md:71-75 (Cam 1-2=Approach 1, Cam 3-4=Approach 2, Cam 5-6=Approach 3).")
    print("Cross-approach topology found in repo: NONE (no cross-approach edges invented).")
    print("Exact undirected off-diagonal camera pairs (1-indexed):", [(u + 1, v + 1) for u, v in PHYSICAL_APPROACH_PAIRS_0IDX], "+ self-loops (1..6).")

    proc_dir = _resolve_processed_dir(cfg)
    test_df = pd.read_parquet(proc_dir / cfg["data"]["test_filename"]).sort_index()
    tv_df, df_interim_tv, test_dates = load_train_val_only(cfg)
    df_interim_all = pd.read_parquet(_resolve_interim_path(cfg)).sort_index()
    assert set(tv_df.index.strftime("%Y-%m-%d").unique()).isdisjoint(test_dates)

    cv_cfg = cfg["model_selection"]["cv"]
    folds = generate_expanding_blocked_folds(
        tv_df,
        n_folds=int(cv_cfg["n_folds"]),
        val_block_days=int(cv_cfg["val_block_days"]),
        gap_days=int(cv_cfg["gap_days"]),
        inner_val_days=int(cv_cfg["inner_val_days"]),
        inner_gap_days=int(cv_cfg["inner_gap_days"]),
        excluded_dates=test_dates,
    )

    feat_6cam_tv = build_6cam_engineered_table(df_interim_tv, tv_df.index)
    feat_6cam_test = build_6cam_engineered_table(df_interim_all, test_df.index)
    q_cam_cols = [q for q, _ in CAMERA_NODE_COLS]

    X_tv_node = build_intraday_node_tensors(df_interim_tv, tv_df.index, CAMERA_NODE_COLS, 5)
    X_te_node = build_intraday_node_tensors(df_interim_all, test_df.index, CAMERA_NODE_COLS, 5)
    ctx_tv = feat_6cam_tv.loc[tv_df.index, GLOBAL_CONTEXT_COLS].to_numpy(np.float32)
    ctx_te = feat_6cam_test.loc[test_df.index, GLOBAL_CONTEXT_COLS].to_numpy(np.float32)
    y_tv = tv_df[HORIZONS].to_numpy(np.float32)
    y_te = test_df[HORIZONS].to_numpy(np.float32)

    fold_cache: Dict[int, Dict[str, Any]] = {}
    oof_ts_list, oof_y_list, oof_fids_list = [], [], []
    for f in folds:
        f_tr = _slice_by_dates(tv_df, f.train_dates)
        f_va = _slice_by_dates(tv_df, f.val_dates)
        oof_ts_list.append(f_va.index)
        oof_y_list.append(f_va[HORIZONS].to_numpy(float))
        oof_fids_list.append(np.full(len(f_va), f.fold_id, dtype=int))
        fold_cache[f.fold_id] = {
            "X_ftr": build_intraday_node_tensors(df_interim_tv, f_tr.index, CAMERA_NODE_COLS, 5),
            "X_fva": build_intraday_node_tensors(df_interim_tv, f_va.index, CAMERA_NODE_COLS, 5),
            "ctx_ftr": feat_6cam_tv.loc[f_tr.index, GLOBAL_CONTEXT_COLS].to_numpy(np.float32),
            "ctx_fva": feat_6cam_tv.loc[f_va.index, GLOBAL_CONTEXT_COLS].to_numpy(np.float32),
            "y_ftr": f_tr[HORIZONS].to_numpy(np.float32),
            "df_interim_ftr": _slice_by_dates(df_interim_tv, f.train_dates),
        }

    oof_idx = pd.DatetimeIndex(np.concatenate([idx.to_numpy() for idx in oof_ts_list]))
    oof_y_mat = np.vstack(oof_y_list)
    oof_fids_arr = np.concatenate(oof_fids_list)

    jobs: List[Dict[str, Any]] = []
    for v_name, spec in variants.items():
        adj_te = build_a3_static_adjacency(spec["adj_type"], df_interim_tv, q_cam_cols)
        for f in folds:
            fc = fold_cache[f.fold_id]
            adj_f = build_a3_static_adjacency(spec["adj_type"], fc["df_interim_ftr"], q_cam_cols)
            for s in seeds:
                jobs.append({
                    "job_key": ("OOF", f.fold_id, v_name, s),
                    "fold_id": f.fold_id,
                    "variant": v_name,
                    "spec": spec,
                    "hp": base_hp,
                    "seed": s,
                    "fixed_epochs": fixed_epochs,
                    "X_tr": fc["X_ftr"],
                    "X_ev": fc["X_fva"],
                    "ctx_tr": fc["ctx_ftr"],
                    "ctx_ev": fc["ctx_fva"],
                    "y_tr": fc["y_ftr"],
                    "adj_norm": adj_f,
                    "collect_diagnostics": False,
                })
        for s in seeds:
            jobs.append({
                "job_key": ("TEST", -1, v_name, s),
                "fold_id": -1,
                "variant": v_name,
                "spec": spec,
                "hp": base_hp,
                "seed": s,
                "fixed_epochs": fixed_epochs,
                "X_tr": X_tv_node,
                "X_ev": X_te_node,
                "ctx_tr": ctx_tv,
                "ctx_ev": ctx_te,
                "y_tr": y_tv,
                "adj_norm": adj_te,
                "collect_diagnostics": True,
            })

    print(f"[A3 Ablation] Running {len(jobs)} fixed-epoch jobs ({len(variants)} variants x 6 fits x {len(seeds)} seeds, workers={max_workers})...")
    if max_workers > 1:
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            res_list = list(pool.map(_run_a3_worker, jobs))
    else:
        res_list = [_run_a3_worker(j) for j in jobs]

    res_map = {r["job_key"]: r for r in res_list}

    pred_frames: List[pd.DataFrame] = []
    diag_rows: List[Dict[str, Any]] = []
    learned_adjs: List[np.ndarray] = []

    for v_name, spec in variants.items():
        for s in seeds:
            oof_p = np.vstack([res_map[("OOF", f.fold_id, v_name, s)]["preds"] for f in folds])
            pred_frames.append(
                _eval_and_format_predictions("Protocol_X_A3", "OOF_CV", v_name, "A3_Ablation", str(s), oof_idx, oof_y_mat, oof_p, oof_fids_arr)
            )
            te_r = res_map[("TEST", -1, v_name, s)]
            pred_frames.append(
                _eval_and_format_predictions("Protocol_X_A3", "Test", v_name, "A3_Ablation", str(s), test_df.index, y_te.astype(float), te_r["preds"])
            )
            for ld in te_r["layer_diag"]:
                diag_rows.append({"variant": v_name, "seed": s, **ld})
            if te_r["adj_learned"] is not None:
                learned_adjs.append(te_r["adj_learned"])

    preds_df = pd.concat(pred_frames, ignore_index=True)

    # Assert Identity matches GRU_Only reference bit-for-bit / within 1e-6 on Test & OOF
    for scope in ("OOF_CV", "Test"):
        p_ref = preds_df[(preds_df["model"] == "A3_GRU_Only_ref") & (preds_df["split_scope"] == scope)].sort_values(["seed", "timestamp", "horizon"])
        p_id = preds_df[(preds_df["model"] == "A3_Adj_Identity") & (preds_df["split_scope"] == scope)].sort_values(["seed", "timestamp", "horizon"])
        max_id_diff = float(np.max(np.abs(p_ref["y_pred"].to_numpy() - p_id["y_pred"].to_numpy())))
        print(f"[A3 Identity Check - {scope}] max |pred(Identity) - pred(GRU_Only_ref)| = {max_id_diff:.2e}")
        assert max_id_diff < 1e-6, f"Identity failed to match GRU_Only_ref on {scope}: {max_id_diff}"

    per_seed_df = _summarize_metrics(preds_df)
    preds_df.to_parquet(res_dir / "a3_predictions.parquet", index=False)
    per_seed_df.to_csv(res_dir / "a3_per_variant_per_seed_metrics.csv", index=False)

    diag_df = pd.DataFrame(diag_rows)
    diag_agg = (
        diag_df.groupby(["variant", "layer_idx", "is_final_layer"], as_index=False)
        .agg(
            across_node_var=("across_node_var", "mean"),
            across_node_var_per_dim=("across_node_var_per_dim", "mean"),
            dirichlet_energy_complete=("dirichlet_energy_complete", "mean"),
            dirichlet_energy_adj=("dirichlet_energy_adj", "mean"),
            mean_node_cosine_sim=("mean_node_cosine_sim", "mean"),
        )
    )
    diag_agg.to_csv(res_dir / "a3_oversmoothing_by_layer.csv", index=False)

    if learned_adjs:
        mean_adj = np.mean(learned_adjs, axis=0)
        pd.DataFrame(mean_adj, index=q_cam_cols, columns=q_cam_cols).to_csv(res_dir / "a3_learned_adjacency.csv")

    # Separate A3 Holm family on strata (a) Test_6d, (b) OOF_Folds4_5_8d, (c) OOF_plus_Test_26d
    preds_df["timestamp"] = pd.to_datetime(preds_df["timestamp"])
    avg_oof = (
        preds_df[preds_df["split_scope"] == "OOF_CV"]
        .groupby(["model", "timestamp", "date", "horizon"], as_index=False)
        .agg(y_true=("y_true", "first"), y_pred=("y_pred", "mean"))
    )
    avg_oof["abs_err"] = np.abs(avg_oof["y_true"] - avg_oof["y_pred"])
    ts_fids = preds_df[preds_df["split_scope"] == "OOF_CV"][["timestamp", "fold_id"]].drop_duplicates()
    avg_oof_f45 = avg_oof.merge(ts_fids, on="timestamp", how="left")
    avg_oof_f45 = avg_oof_f45[avg_oof_f45["fold_id"].isin([4, 5])].drop(columns=["fold_id"]).copy()

    avg_te = (
        preds_df[preds_df["split_scope"] == "Test"]
        .groupby(["model", "timestamp", "date", "horizon"], as_index=False)
        .agg(y_true=("y_true", "first"), y_pred=("y_pred", "mean"))
    )
    avg_te["abs_err"] = np.abs(avg_te["y_true"] - avg_te["y_pred"])
    avg_comb = pd.concat([avg_oof, avg_te], ignore_index=True)

    a3_strata = {
        "Test_6d": avg_te,
        "OOF_Folds4_5_8d": avg_oof_f45,
        "OOF_plus_Test_26d": avg_comb,
    }

    n_boot = int(plan["bootstrap_replicates"])
    boot_seed = int(plan["bootstrap_seed"])
    delta_min = float(plan["min_meaningful_diff_mae"])
    nw_maxlags = int(plan["inference"]["dm_nw_maxlags"])
    hln_h = int(plan["inference"]["dm_hln_horizon"])
    a3_pairs: List[Tuple[str, str]] = [tuple(p) for p in a3_cfg["pairwise_comparisons"]]

    a3_inf_rows: List[Dict[str, Any]] = []
    for strat_name, df_s in a3_strata.items():
        tmp_rows: List[Dict[str, Any]] = []
        raw_boot, raw_dm = [], []
        for m1, m2 in a3_pairs:
            st = _compute_pair_stats(
                df_s[df_s["model"] == m1], df_s[df_s["model"] == m2], n_boot, boot_seed, nw_maxlags, hln_h
            )
            raw_boot.append(st["raw_p_boot"])
            raw_dm.append(st["raw_p_dm"])
            tmp_rows.append({"stratum": strat_name, "model_1": m1, "model_2": m2, "holm_family_size": len(a3_pairs), **st})
        hb = holm_bonferroni(raw_boot)
        hd = holm_bonferroni(raw_dm)
        for row, p_hb, p_hd in zip(tmp_rows, hb, hd):
            row["holm_p_boot"] = p_hb
            row["holm_p_dm"] = p_hd
            row["verdict"] = classify_verdict_v2(
                row["mae_diff_m1_minus_m2"], row["day_boot_ci_low"], row["day_boot_ci_high"], p_hb, delta_min
            )
            a3_inf_rows.append(row)

    a3_pair_df = pd.DataFrame(a3_inf_rows)
    a3_pair_df.to_csv(res_dir / "pairwise_tests_a3.csv", index=False)

    # Compact summary merging per-seed MAE, seed-ensemble MAE, and final-layer over-smoothing diagnostics
    te_ps = per_seed_df[(per_seed_df["split_scope"] == "Test") & (per_seed_df["test_subset"] == "All")]
    te_agg = te_ps.groupby("model", as_index=False).agg(test_mae_seed_mean=("mae", "mean"), test_mae_seed_std=("mae", "std"))
    te_ens = avg_te.groupby("model", as_index=False).agg(test_mae_ens=("abs_err", "mean"))
    oof_ps = per_seed_df[per_seed_df["split_scope"] == "OOF_CV"].groupby("model", as_index=False).agg(oof_mae_seed_mean=("mae", "mean"), oof_mae_seed_std=("mae", "std"))
    oof_ens = avg_oof.groupby("model", as_index=False).agg(oof_mae_ens=("abs_err", "mean"))
    comb_ens = avg_comb.groupby("model", as_index=False).agg(comb26_mae_ens=("abs_err", "mean"))
    final_diag = diag_agg[diag_agg["is_final_layer"]].rename(columns={"variant": "model"})

    summary = (
        te_agg.merge(te_ens, on="model")
        .merge(oof_ps, on="model")
        .merge(oof_ens, on="model")
        .merge(comb_ens, on="model")
        .merge(final_diag[["model", "layer_idx", "across_node_var", "dirichlet_energy_complete", "dirichlet_energy_adj", "mean_node_cosine_sim"]], on="model")
        .sort_values("test_mae_seed_mean")
    )
    summary.to_csv(res_dir / "a3_variant_summary.csv", index=False)

    print("\n=== PART A3 VARIANT SUMMARY (Test 288 Origins + Over-Smoothing Diagnostics) ===")
    print(summary[["model", "test_mae_seed_mean", "test_mae_seed_std", "test_mae_ens", "comb26_mae_ens", "across_node_var", "mean_node_cosine_sim"]].round(4).to_string(index=False))
    return {"summary": summary, "oversmoothing_by_layer": diag_agg, "pairwise_a3": a3_pair_df}


def run_sliding_window_learning_curve(
    plan_path: Path = DEFAULT_V2_PLAN_PATH,
    config_path: Path = DEFAULT_CONFIG_PATH,
    max_workers: int = 4,
    out_dir: Optional[Path] = None,
) -> pd.DataFrame:
    """Part P7: Sliding-window (LAST n days before Test) vs expanding learning curve."""
    cfg = load_config(str(config_path))
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    seeds = [int(s) for s in plan["seeds"]]
    res_dir = out_dir or (PROJECT_ROOT / "results" / "a3")
    res_dir.mkdir(parents=True, exist_ok=True)

    # Load exact tuned N=6 Protocol X HPs & median epochs from random_search_trials.csv
    trials_df = pd.read_csv(PROJECT_ROOT / "results" / "equal_protocol" / "random_search_trials.csv")
    px_trials = trials_df[trials_df["protocol"] == "Protocol_X"]

    def _modal_hp(model_name: str) -> Tuple[Dict[str, Any], Optional[int]]:
        sub = px_trials[px_trials["model"] == model_name]
        tis = [int(sub[sub["fold_id"] == f].sort_values("inner_val_mae").iloc[0]["trial_idx"]) for f in range(1, 6)]
        counts = Counter(tis)
        mean_by_ti = {ti: float(sub[sub["trial_idx"] == ti]["inner_val_mae"].mean()) for ti in sub["trial_idx"].unique()}
        best_ti = sorted(counts.items(), key=lambda kv: (-kv[1], mean_by_ti[kv[0]], kv[0]))[0][0]
        hp = json.loads(sub[sub["trial_idx"] == best_ti].iloc[0]["hp_json"])
        eps = [sub[sub["fold_id"] == f].sort_values("inner_val_mae").iloc[0]["best_epoch"] for f in range(1, 6)]
        med_ep = None if pd.isna(eps[0]) else int(round(float(np.median(eps))))
        return hp, med_ep

    xgb_hp, _ = _modal_hp("XGBoost_Exp_B_App1_App2")
    dl_hps = {m: _modal_hp(m) for m in ("GRU_6Node_matched", "LSTM_6Node_matched", "GCN_GRU_6Node_matched")}

    proc_dir = _resolve_processed_dir(cfg)
    test_df = pd.read_parquet(proc_dir / cfg["data"]["test_filename"]).sort_index()
    tv_df, df_interim_tv, _ = load_train_val_only(cfg)
    df_interim_all = pd.read_parquet(_resolve_interim_path(cfg)).sort_index()
    feat_6cam_tv = build_6cam_engineered_table(df_interim_tv, tv_df.index)
    feat_6cam_te = build_6cam_engineered_table(df_interim_all, test_df.index)
    xgb_b_cols = get_ablation_feature_sets()["Exp_B_App1_App2"]
    tv_dates = sorted(tv_df.index.strftime("%Y-%m-%d").unique())
    q_cam_cols = [q for q, _ in CAMERA_NODE_COLS]

    X_te_node = build_intraday_node_tensors(df_interim_all, test_df.index, CAMERA_NODE_COLS, 5)
    ctx_te = feat_6cam_te.loc[test_df.index, GLOBAL_CONTEXT_COLS].to_numpy(np.float32)
    y_test_mat = test_df[HORIZONS].to_numpy(float)

    rows: List[Dict[str, Any]] = []
    dl_jobs: List[Dict[str, Any]] = []
    for n_days in (14, 21, 28, 34):
        sub_dates = tuple(tv_dates[-n_days:])  # LAST n days immediately preceding December Test
        sub_df = _slice_by_dates(tv_df, sub_dates)
        window_span = f"{sub_dates[0]}..{sub_dates[-1]}"

        for s in seeds:
            p_xgb = _tab_predict_single("XGBoost", xgb_hp, s, sub_df[xgb_b_cols], sub_df, test_df[xgb_b_cols])
            rows.append({
                "window_mode": "sliding_last_n_days",
                "train_days": n_days,
                "train_rows": len(sub_df),
                "date_span": window_span,
                "model": "XGBoost_Exp_B_App1_App2",
                "seed": s,
                "test_mae": float(np.mean(np.abs(y_test_mat - p_xgb))),
            })

        X_tr_n = build_intraday_node_tensors(df_interim_tv, sub_df.index, CAMERA_NODE_COLS, 5)
        ctx_tr = feat_6cam_tv.loc[sub_df.index, GLOBAL_CONTEXT_COLS].to_numpy(np.float32)
        _, adj_df = build_correlation_adjacency(_slice_by_dates(df_interim_tv, sub_dates), q_cam_cols, 0.0)
        adj_n = adj_df.to_numpy(np.float32)

        for m_lbl, arch in (("GRU_6Node_matched", "gru_only"), ("LSTM_6Node_matched", "lstm"), ("GCN_GRU_6Node_matched", "gcn_gru")):
            hp_m, med_ep = dl_hps[m_lbl]
            for s in seeds:
                dl_jobs.append({
                    "job_key": (n_days, m_lbl, s),
                    "fold_id": n_days,
                    "variant": m_lbl,
                    "date_span": window_span,
                    "spec": {"arch_type": "gcn_gru" if arch == "gcn_gru" else "gru_only", "n_gcn_layers": 1, "use_residual": False, "adj_type": "corr_clipped" if arch == "gcn_gru" else "identity"},
                    "lstm_arch": arch,
                    "hp": hp_m,
                    "seed": s,
                    "fixed_epochs": int(med_ep),
                    "X_tr": X_tr_n,
                    "X_ev": X_te_node,
                    "ctx_tr": ctx_tr,
                    "ctx_ev": ctx_te,
                    "y_tr": sub_df[HORIZONS].to_numpy(np.float32),
                    "adj_norm": adj_n,
                    "collect_diagnostics": False,
                })

    # Reuse equal_protocol._run_dl_worker so LSTM_6Node_matched is also handled cleanly
    from src.equal_protocol import _run_dl_worker
    eq_jobs = [
        {
            "job_key": j["job_key"],
            "fold_id": j["fold_id"],
            "model": j["variant"],
            "seed": j["seed"],
            "scaler_mode": "fixed_epoch",
            "fixed_epochs": j["fixed_epochs"],
            "variant": "matched",
            "arch_type": j["lstm_arch"],
            "hp": j["hp"],
            "X_tr": j["X_tr"],
            "X_ev": j["X_ev"],
            "ctx_tr": j["ctx_tr"],
            "ctx_ev": j["ctx_ev"],
            "y_tr": j["y_tr"],
            "adj_norm": j["adj_norm"],
        }
        for j in dl_jobs
    ]
    print(f"[Part P7 Sliding Learning Curve] Running {len(eq_jobs)} DL jobs across last {{14,21,28,34}} days...")
    if max_workers > 1:
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            dl_res = list(pool.map(_run_dl_worker, eq_jobs))
    else:
        dl_res = [_run_dl_worker(j) for j in eq_jobs]

    span_map = {j["job_key"]: j["date_span"] for j in dl_jobs}
    for r in dl_res:
        rows.append({
            "window_mode": "sliding_last_n_days",
            "train_days": r["fold_id"],
            "train_rows": r["fold_id"] * 48,
            "date_span": span_map[r["job_key"]],
            "model": r["model"],
            "seed": r["seed"],
            "test_mae": float(np.mean(np.abs(y_test_mat - r["preds"]))),
        })

    sw_df = (
        pd.DataFrame(rows)
        .groupby(["window_mode", "train_days", "train_rows", "date_span", "model"], as_index=False)
        .agg(test_mae_mean=("test_mae", "mean"), test_mae_std=("test_mae", "std"))
    )

    # Compute relative improvement from 14d -> 28d and 14d -> 34d
    rel_map_14 = sw_df[sw_df["train_days"] == 14].set_index("model")["test_mae_mean"].to_dict()
    sw_df["abs_change_vs_14d"] = sw_df.apply(lambda r: r["test_mae_mean"] - rel_map_14[r["model"]], axis=1)
    sw_df["rel_improvement_pct_vs_14d"] = sw_df.apply(
        lambda r: 100.0 * (rel_map_14[r["model"]] - r["test_mae_mean"]) / rel_map_14[r["model"]], axis=1
    )
    sw_df["note"] = "Sliding window ending Nov 28 (avoids confounding data size with recency); Test seen prior to A1"

    sw_df.to_csv(res_dir / "sliding_window_learning_curve.csv", index=False)
    print("\n=== PART P7: SLIDING-WINDOW LEARNING CURVE (Last 14 / 21 / 28 / 34 Days -> Test 288) ===")
    print(sw_df[["train_days", "date_span", "model", "test_mae_mean", "test_mae_std", "rel_improvement_pct_vs_14d"]].round(4).to_string(index=False))
    return sw_df


def _run_tabular_protocol_x(
    model_label: str,
    est_name: str,
    feat_cols: List[str],
    tv_feat_src: pd.DataFrame,
    te_feat_src: pd.DataFrame,
    tv_df: pd.DataFrame,
    test_df: pd.DataFrame,
    folds: List[Any],
    grid: List[Dict[str, Any]],
    seeds: List[int],
    search_seed: int,
) -> Dict[str, Any]:
    """Run exact Protocol X random search -> OOF 5 seeds -> 34d Test 5 seeds for tabular model."""
    winning_tis: List[int] = []
    trial_scores: Dict[int, List[float]] = {ti: [] for ti in range(len(grid))}
    oof_preds: Dict[int, List[np.ndarray]] = {s: [] for s in seeds}
    trial_rows: List[Dict[str, Any]] = []

    for f in folds:
        in_tr = _slice_by_dates(tv_df, f.inner_train_dates)
        in_va = _slice_by_dates(tv_df, f.inner_val_dates)
        f_tr = _slice_by_dates(tv_df, f.train_dates)
        f_va = _slice_by_dates(tv_df, f.val_dates)
        X_itr = _slice_by_dates(tv_feat_src, f.inner_train_dates)[feat_cols]
        X_iva = _slice_by_dates(tv_feat_src, f.inner_val_dates)[feat_cols]
        X_ftr = _slice_by_dates(tv_feat_src, f.train_dates)[feat_cols]
        X_fva = _slice_by_dates(tv_feat_src, f.val_dates)[feat_cols]

        best_ti = 0
        best_mae = float("inf")
        for ti, hp in enumerate(grid):
            p_iva = _tab_predict_single(est_name, hp, search_seed, X_itr, in_tr, X_iva)
            mae_4h = float(np.mean(np.abs(in_va[HORIZONS].to_numpy(float) - p_iva)))
            trial_scores[ti].append(mae_4h)
            trial_rows.append({"fold_id": f.fold_id, "model": model_label, "trial_idx": ti, "hp_json": json.dumps(hp, sort_keys=True), "inner_val_mae": mae_4h, "best_epoch": None})
            if mae_4h < best_mae:
                best_mae = mae_4h
                best_ti = ti
        winning_tis.append(best_ti)
        for s in seeds:
            oof_preds[s].append(_tab_predict_single(est_name, grid[best_ti], s, X_ftr, f_tr, X_fva))

    counts = Counter(winning_tis)
    final_ti = sorted(counts.items(), key=lambda kv: (-kv[1], float(np.mean(trial_scores[kv[0]])), kv[0]))[0][0]
    X_tv_full = tv_feat_src.loc[tv_df.index, feat_cols]
    X_te_full = te_feat_src.loc[test_df.index, feat_cols]
    test_preds = {s: _tab_predict_single(est_name, grid[final_ti], s, X_tv_full, tv_df, X_te_full) for s in seeds}
    oof_stacked = {s: np.vstack(oof_preds[s]) for s in seeds}
    return {
        "trial_rows": trial_rows,
        "final_ti": final_ti,
        "best_inner_val_mae": float(np.mean(trial_scores[final_ti])),
        "oof_preds": oof_stacked,
        "test_preds": test_preds,
    }


def run_p6_tuning_sensitivity_n24(
    plan_path: Path = DEFAULT_V2_PLAN_PATH,
    config_path: Path = DEFAULT_CONFIG_PATH,
    max_workers: int = 4,
    out_dir: Optional[Path] = None,
) -> pd.DataFrame:
    """Part P6 (EXPLORATORY): Symmetric N=24 vs N=6 tuning sensitivity under Protocol X."""
    from src.equal_protocol import _run_dl_worker

    cfg = load_config(str(config_path))
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    p6_cfg = plan["p6_tuning_sensitivity"]
    seeds = [int(s) for s in plan["seeds"]]
    search_seed = int(p6_cfg["search_sampler_seed"])
    xgb_grid_24 = p6_cfg["search_spaces_n24"]["XGBoost"]
    dl_grid_24 = p6_cfg["search_spaces_n24"]["DL"]

    res_dir = out_dir or (PROJECT_ROOT / "results" / "inference_v2")
    res_dir.mkdir(parents=True, exist_ok=True)

    proc_dir = _resolve_processed_dir(cfg)
    test_df = pd.read_parquet(proc_dir / cfg["data"]["test_filename"]).sort_index()
    tv_df, df_interim_tv, test_dates = load_train_val_only(cfg)
    df_interim_all = pd.read_parquet(_resolve_interim_path(cfg)).sort_index()

    cv_cfg = cfg["model_selection"]["cv"]
    folds = generate_expanding_blocked_folds(
        tv_df,
        n_folds=int(cv_cfg["n_folds"]),
        val_block_days=int(cv_cfg["val_block_days"]),
        gap_days=int(cv_cfg["gap_days"]),
        inner_val_days=int(cv_cfg["inner_val_days"]),
        inner_gap_days=int(cv_cfg["inner_gap_days"]),
        excluded_dates=test_dates,
    )

    ablation_sets = get_ablation_feature_sets()
    feat_6cam_tv = build_6cam_engineered_table(df_interim_tv, tv_df.index)
    feat_6cam_te = build_6cam_engineered_table(df_interim_all, test_df.index)
    feat_6cam_cols = get_xgb_6cam_feature_cols()
    q_cam_cols = [q for q, _ in CAMERA_NODE_COLS]

    oof_y_mat = np.vstack([_slice_by_dates(tv_df, f.val_dates)[HORIZONS].to_numpy(float) for f in folds])
    y_te_mat = test_df[HORIZONS].to_numpy(float)

    n24_summary_rows: List[Dict[str, Any]] = []
    trial_logs: List[Dict[str, Any]] = []

    for m_lbl, feat_cols, tv_src, te_src in [
        ("XGBoost_Exp_B_App1_App2", ablation_sets["Exp_B_App1_App2"], tv_df, test_df),
        ("XGBoost_6Cam", feat_6cam_cols, feat_6cam_tv, feat_6cam_te),
    ]:
        print(f"[P6 N=24] Running tabular random search (24 trials x 5 folds) for {m_lbl}...")
        out_t = _run_tabular_protocol_x(
            m_lbl, "XGBoost", feat_cols, tv_src, te_src, tv_df, test_df, folds, xgb_grid_24, seeds, search_seed
        )
        trial_logs.extend(out_t["trial_rows"])
        te_maes = [float(np.mean(np.abs(y_te_mat - out_t["test_preds"][s]))) for s in seeds]
        oof_maes = [float(np.mean(np.abs(oof_y_mat - out_t["oof_preds"][s]))) for s in seeds]
        te_ens_mae = float(np.mean(np.abs(y_te_mat - np.mean([out_t["test_preds"][s] for s in seeds], axis=0))))
        oof_ens_mae = float(np.mean(np.abs(oof_y_mat - np.mean([out_t["oof_preds"][s] for s in seeds], axis=0))))
        n24_summary_rows.append({
            "model": m_lbl,
            "n_trials": 24,
            "winning_trial_idx": out_t["final_ti"],
            "winning_hp_json": json.dumps(xgb_grid_24[out_t["final_ti"]], sort_keys=True),
            "cv_inner_val_mae_winning_trial": out_t["best_inner_val_mae"],
            "oof_20d_mae_seed_mean": float(np.mean(oof_maes)),
            "oof_20d_mae_ens": oof_ens_mae,
            "test_6d_mae_seed_mean": float(np.mean(te_maes)),
            "test_6d_mae_seed_std": float(np.std(te_maes, ddof=1)),
            "test_6d_mae_ens": te_ens_mae,
        })

    # DL models: LSTM_6Node_matched & GRU_6Node_matched
    dl_targets = [("GRU_6Node_matched", "gru_only"), ("LSTM_6Node_matched", "lstm")]
    fold_cache: Dict[int, Dict[str, Any]] = {}
    search_jobs: List[Dict[str, Any]] = []
    for f in folds:
        in_tr = _slice_by_dates(tv_df, f.inner_train_dates)
        in_va = _slice_by_dates(tv_df, f.inner_val_dates)
        f_tr = _slice_by_dates(tv_df, f.train_dates)
        f_va = _slice_by_dates(tv_df, f.val_dates)
        fold_cache[f.fold_id] = {
            "X_itr": build_intraday_node_tensors(df_interim_tv, in_tr.index, CAMERA_NODE_COLS, 5),
            "X_iva": build_intraday_node_tensors(df_interim_tv, in_va.index, CAMERA_NODE_COLS, 5),
            "X_ftr": build_intraday_node_tensors(df_interim_tv, f_tr.index, CAMERA_NODE_COLS, 5),
            "X_fva": build_intraday_node_tensors(df_interim_tv, f_va.index, CAMERA_NODE_COLS, 5),
            "ctx_itr": feat_6cam_tv.loc[in_tr.index, GLOBAL_CONTEXT_COLS].to_numpy(np.float32),
            "ctx_iva": feat_6cam_tv.loc[in_va.index, GLOBAL_CONTEXT_COLS].to_numpy(np.float32),
            "ctx_ftr": feat_6cam_tv.loc[f_tr.index, GLOBAL_CONTEXT_COLS].to_numpy(np.float32),
            "ctx_fva": feat_6cam_tv.loc[f_va.index, GLOBAL_CONTEXT_COLS].to_numpy(np.float32),
            "y_itr": in_tr[HORIZONS].to_numpy(np.float32),
            "y_iva": in_va[HORIZONS].to_numpy(np.float32),
            "y_ftr": f_tr[HORIZONS].to_numpy(np.float32),
        }
        fc = fold_cache[f.fold_id]
        for m_lbl, arch in dl_targets:
            for ti, hp in enumerate(dl_grid_24):
                search_jobs.append({
                    "job_key": (f.fold_id, m_lbl, ti), "fold_id": f.fold_id, "model": m_lbl,
                    "trial_idx": ti, "seed": search_seed, "scaler_mode": "early_stop",
                    "variant": "matched", "arch_type": arch, "hp": hp,
                    "X_tr": fc["X_itr"], "X_va": fc["X_iva"], "X_ev": fc["X_iva"],
                    "ctx_tr": fc["ctx_itr"], "ctx_va": fc["ctx_iva"], "ctx_ev": fc["ctx_iva"],
                    "y_tr": fc["y_itr"], "y_va": fc["y_iva"], "adj_norm": None,
                })

    print(f"[P6 N=24] Running {len(search_jobs)} DL random-search jobs (workers={max_workers})...")
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        search_res = list(pool.map(_run_dl_worker, search_jobs))

    best_fm: Dict[Tuple[int, str], Tuple[int, int, float]] = {}
    for res in search_res:
        trial_logs.append({
            "fold_id": res["fold_id"], "model": res["model"], "trial_idx": res["trial_idx"],
            "hp_json": json.dumps(dl_grid_24[res["trial_idx"]], sort_keys=True),
            "inner_val_mae": res["best_val_mae"], "best_epoch": res["best_epoch"],
        })
        key = (res["fold_id"], res["model"])
        cur = best_fm.get(key)
        if cur is None or res["best_val_mae"] < cur[2]:
            best_fm[key] = (res["trial_idx"], res["best_epoch"], res["best_val_mae"])

    X_tv_node = build_intraday_node_tensors(df_interim_tv, tv_df.index, CAMERA_NODE_COLS, 5)
    X_te_node = build_intraday_node_tensors(df_interim_all, test_df.index, CAMERA_NODE_COLS, 5)
    ctx_tv_full = feat_6cam_tv.loc[tv_df.index, GLOBAL_CONTEXT_COLS].to_numpy(np.float32)
    ctx_te_full = feat_6cam_te.loc[test_df.index, GLOBAL_CONTEXT_COLS].to_numpy(np.float32)
    y_tv_mat = tv_df[HORIZONS].to_numpy(np.float32)

    ot_jobs: List[Dict[str, Any]] = []
    win_meta: Dict[str, Tuple[int, int, float]] = {}
    for m_lbl, arch in dl_targets:
        fold_tis = [best_fm[(f.fold_id, m_lbl)][0] for f in folds]
        fold_eps = [best_fm[(f.fold_id, m_lbl)][1] for f in folds]
        counts = Counter(fold_tis)
        m_logs = [r for r in trial_logs if r["model"] == m_lbl]
        mean_by_ti = {ti: float(np.mean([r["inner_val_mae"] for r in m_logs if r["trial_idx"] == ti])) for ti in range(24)}
        final_ti = sorted(counts.items(), key=lambda kv: (-kv[1], mean_by_ti[kv[0]], kv[0]))[0][0]
        median_ep = int(round(float(np.median(fold_eps))))
        win_meta[m_lbl] = (final_ti, median_ep, mean_by_ti[final_ti])

        for f in folds:
            fc = fold_cache[f.fold_id]
            ti_f, ep_f, _ = best_fm[(f.fold_id, m_lbl)]
            for s in seeds:
                ot_jobs.append({
                    "job_key": ("OOF", f.fold_id, m_lbl, s), "fold_id": f.fold_id, "model": m_lbl,
                    "seed": s, "scaler_mode": "fixed_epoch", "fixed_epochs": ep_f,
                    "variant": "matched", "arch_type": arch, "hp": dl_grid_24[ti_f],
                    "X_tr": fc["X_ftr"], "X_ev": fc["X_fva"], "ctx_tr": fc["ctx_ftr"], "ctx_ev": fc["ctx_fva"],
                    "y_tr": fc["y_ftr"], "adj_norm": None,
                })
        for s in seeds:
            ot_jobs.append({
                "job_key": ("TEST", -1, m_lbl, s), "fold_id": -1, "model": m_lbl,
                "seed": s, "scaler_mode": "fixed_epoch", "fixed_epochs": median_ep,
                "variant": "matched", "arch_type": arch, "hp": dl_grid_24[final_ti],
                "X_tr": X_tv_node, "X_ev": X_te_node, "ctx_tr": ctx_tv_full, "ctx_ev": ctx_te_full,
                "y_tr": y_tv_mat, "adj_norm": None,
            })

    print(f"[P6 N=24] Running {len(ot_jobs)} DL 5-seed OOF & Test jobs (workers={max_workers})...")
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        ot_res = list(pool.map(_run_dl_worker, ot_jobs))
    ot_map = {r["job_key"]: r["preds"] for r in ot_res}

    for m_lbl, _ in dl_targets:
        final_ti, median_ep, inner_mae = win_meta[m_lbl]
        oof_s = [np.vstack([ot_map[("OOF", f.fold_id, m_lbl, s)] for f in folds]) for s in seeds]
        te_s = [ot_map[("TEST", -1, m_lbl, s)] for s in seeds]
        oof_maes = [float(np.mean(np.abs(oof_y_mat - p))) for p in oof_s]
        te_maes = [float(np.mean(np.abs(y_te_mat - p))) for p in te_s]
        oof_ens_mae = float(np.mean(np.abs(oof_y_mat - np.mean(oof_s, axis=0))))
        te_ens_mae = float(np.mean(np.abs(y_te_mat - np.mean(te_s, axis=0))))
        n24_summary_rows.append({
            "model": m_lbl,
            "n_trials": 24,
            "winning_trial_idx": final_ti,
            "winning_hp_json": json.dumps({**dl_grid_24[final_ti], "median_epoch": median_ep}, sort_keys=True),
            "cv_inner_val_mae_winning_trial": inner_mae,
            "oof_20d_mae_seed_mean": float(np.mean(oof_maes)),
            "oof_20d_mae_ens": oof_ens_mae,
            "test_6d_mae_seed_mean": float(np.mean(te_maes)),
            "test_6d_mae_seed_std": float(np.std(te_maes, ddof=1)),
            "test_6d_mae_ens": te_ens_mae,
        })

    # Combine N=6 (primary, loaded from existing v1 outputs) side-by-side with N=24 (exploratory)
    v1_sum = pd.read_csv(PROJECT_ROOT / "results" / "equal_protocol" / "equal_protocol_summary.csv")
    v1_ci = pd.read_csv(PROJECT_ROOT / "results" / "inference" / "model_ci.csv")
    v1_trials = pd.read_csv(PROJECT_ROOT / "results" / "equal_protocol" / "random_search_trials.csv")
    px_t = v1_trials[v1_trials["protocol"] == "Protocol_X"]

    n6_rows: List[Dict[str, Any]] = []
    for m_lbl in [r["model"] for r in n24_summary_rows]:
        sub_t = px_t[px_t["model"] == m_lbl]
        tis = [int(sub_t[sub_t["fold_id"] == f].sort_values("inner_val_mae").iloc[0]["trial_idx"]) for f in range(1, 6)]
        counts = Counter(tis)
        m_by_ti = {ti: float(sub_t[sub_t["trial_idx"] == ti]["inner_val_mae"].mean()) for ti in range(6)}
        win_ti = sorted(counts.items(), key=lambda kv: (-kv[1], m_by_ti[kv[0]], kv[0]))[0][0]
        r_te = v1_sum[(v1_sum["protocol"] == "Protocol_X") & (v1_sum["split_scope"] == "Test") & (v1_sum["test_subset"] == "All") & (v1_sum["model"] == m_lbl)].iloc[0]
        r_oof = v1_sum[(v1_sum["protocol"] == "Protocol_X") & (v1_sum["split_scope"] == "OOF_CV") & (v1_sum["model"] == m_lbl)].iloc[0]
        ci_te = v1_ci[(v1_ci["regime"] == "Protocol_X_Test_6d") & (v1_ci["model"] == m_lbl)].iloc[0]
        ci_oof = v1_ci[(v1_ci["regime"] == "Protocol_X_OOF_20d") & (v1_ci["model"] == m_lbl)].iloc[0]
        n6_rows.append({
            "model": m_lbl,
            "n_trials": 6,
            "winning_trial_idx": win_ti,
            "winning_hp_json": sub_t[sub_t["trial_idx"] == win_ti].iloc[0]["hp_json"],
            "cv_inner_val_mae_winning_trial": m_by_ti[win_ti],
            "oof_20d_mae_seed_mean": float(r_oof["mae_mean"]),
            "oof_20d_mae_ens": float(ci_oof["mae_seed_avg"]),
            "test_6d_mae_seed_mean": float(r_te["mae_mean"]),
            "test_6d_mae_seed_std": float(r_te["mae_seed_std"]),
            "test_6d_mae_ens": float(ci_te["mae_seed_avg"]),
        })

    n6_df = pd.DataFrame(n6_rows).assign(budget_role="Primary (N=6)")
    n24_df = pd.DataFrame(n24_summary_rows).assign(budget_role="Exploratory sensitivity (N=24)")
    both_df = pd.concat([n6_df, n24_df], ignore_index=True)

    pd.DataFrame(trial_logs).to_csv(res_dir / "p6_n24_trials.csv", index=False)
    both_df.to_csv(res_dir / "tuning_sensitivity_n24.csv", index=False)
    print("\n=== PART P6: SYMMETRIC N=6 (PRIMARY) vs N=24 (EXPLORATORY) TUNING SENSITIVITY ===")
    print(both_df[["model", "n_trials", "budget_role", "oof_20d_mae_ens", "test_6d_mae_seed_mean", "test_6d_mae_seed_std", "test_6d_mae_ens"]].round(4).to_string(index=False))
    return both_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Part G, Part A3, Part P7, and Part P6.")
    parser.add_argument(
        "--mode",
        choices=["gate_non_vacuity", "a3_ablation", "sliding_learning_curve", "p6_tuning_sensitivity"],
        required=True,
    )
    parser.add_argument("--plan", type=Path, default=DEFAULT_V2_PLAN_PATH)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--max-workers", type=int, default=4)
    parser.add_argument("--append-audit", action="store_true")
    args = parser.parse_args()

    if args.mode == "gate_non_vacuity":
        run_gate_non_vacuity(config_path=args.config, append_to_audit=args.append_audit)
    elif args.mode == "a3_ablation":
        run_a3_ablation(plan_path=args.plan, config_path=args.config, max_workers=args.max_workers)
    elif args.mode == "sliding_learning_curve":
        run_sliding_window_learning_curve(plan_path=args.plan, config_path=args.config, max_workers=args.max_workers)
    elif args.mode == "p6_tuning_sensitivity":
        run_p6_tuning_sensitivity_n24(plan_path=args.plan, config_path=args.config, max_workers=args.max_workers)


if __name__ == "__main__":
    main()
