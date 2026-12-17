"""
Tests for Part G, Part P1-P4 Inference Patches, Part A3 GCN Ablations, and Plan v2 Integrity.
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd
import pytest

from src.a3_gcn_ablation import (
    PHYSICAL_APPROACH_PAIRS_0IDX,
    build_a3_static_adjacency,
    run_gate_non_vacuity,
)
from src.inference_v2 import build_strata_frames, classify_verdict_v2
from src.statistical_inference import day_block_bootstrap

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _git_blob_oid(commit_sha: str, rel_path: str) -> str:
    return subprocess.check_output(["git", "rev-parse", f"{commit_sha}:{rel_path}"], cwd=PROJECT_ROOT, text=True).strip()


def _worktree_blob_oid(rel_path: str) -> str:
    return subprocess.check_output(["git", "hash-object", str(PROJECT_ROOT / rel_path)], cwd=PROJECT_ROOT, text=True).strip()


def test_selection_lock_and_analysis_plan_v1_byte_identical() -> None:
    """Locks and earlier pre-registered plans must remain byte-identical to their commits."""
    assert _worktree_blob_oid("selection_lock.json") == _git_blob_oid("da0b93d", "selection_lock.json")
    assert _worktree_blob_oid("analysis_plan.json") == _git_blob_oid("7ab6149", "analysis_plan.json")
    assert _worktree_blob_oid("analysis_plan_v2.json") == _git_blob_oid("ef93d68", "analysis_plan_v2.json")


def test_verdict_function_4way_toy_cases() -> None:
    """Verify exact 4-way verdict classification logic (Part P3)."""
    delta = 0.0020
    # 1. CI lies strictly inside [-0.002, +0.002] -> practically equivalent
    assert classify_verdict_v2(-0.0004, -0.0018, 0.0015, p_holm=0.40, delta_min=delta) == "practically equivalent"
    # 2. Wide CI overlapping zero with Holm p >= 0.05 -> inconclusive
    assert classify_verdict_v2(-0.0015, -0.0040, 0.0012, p_holm=0.17, delta_min=delta) == "inconclusive"
    # 3. Holm p < 0.05 and CI overlaps [-0.002, +0.002] -> significant but small
    assert classify_verdict_v2(-0.0055, -0.0103, -0.0016, p_holm=0.038, delta_min=delta) == "significant but small"
    # 4. Holm p < 0.05 and CI lies strictly below -0.002 -> significantly better
    assert classify_verdict_v2(-0.0058, -0.0087, -0.0033, p_holm=0.0068, delta_min=delta) == "significantly better"
    # 5. Holm p < 0.05 and CI lies strictly above +0.002 -> significantly worse
    assert classify_verdict_v2(0.0068, 0.0025, 0.0112, p_holm=0.0468, delta_min=delta) == "significantly worse"


def test_stratified_day_counts_and_disjoint_test_dates() -> None:
    """Strata use exact day counts (6, 8, 26, 3) with zero Test overlap in OOF/Train."""
    eq_preds = pd.read_parquet(PROJECT_ROOT / "results" / "equal_protocol" / "equal_protocol_predictions.parquet")
    strata = build_strata_frames(eq_preds)

    expected_days = {
        "Test_6d": 6,
        "OOF_Folds4_5_8d": 8,
        "OOF_plus_Test_26d": 26,
        "Clean_3d": 3,
    }
    for s_name, n_exp in expected_days.items():
        df_s, _ = strata[s_name]
        assert df_s["date"].nunique() == n_exp
        # Every day has 48 origins * 4 horizons = 192 rows per model
        counts = df_s[df_s["model"] == "XGBoost_Exp_B_App1_App2"].groupby("date")["timestamp"].nunique()
        assert (counts == 48).all()

    test_dates = set(strata["Test_6d"][0]["date"].unique())
    oof_dates = set(strata["OOF_Folds4_5_8d"][0]["date"].unique())
    assert test_dates.isdisjoint(oof_dates)


def test_bootstrap_resamples_whole_48_row_days() -> None:
    """Day-block bootstrap counts are strictly integer multiples of 48-origin days."""
    n_days = 8
    day_sums = np.arange(1, n_days + 1, dtype=float)
    day_counts = np.full(n_days, 48 * 4, dtype=float)
    pt, lo, hi, dist = day_block_bootstrap(day_sums, day_counts, n_boot=500, seed=42)
    assert np.isclose(pt, np.mean(day_sums / day_counts))
    assert lo < pt < hi
    # Total count per bootstrap draw is n_days * 192; each day contribution is quantized by 1 / (8*192)
    scaled = dist * (n_days * 192.0)
    assert np.allclose(scaled, np.round(scaled), atol=1e-9)


def test_a3_variants_single_factor_design_and_physical_adj() -> None:
    """Verify A3 single-factor config diffs in analysis_plan_v2.json and exact physical-block matrix."""
    plan = json.loads((PROJECT_ROOT / "analysis_plan_v2.json").read_text(encoding="utf-8"))
    variants = plan["a3_ablation"]["variants"]
    base = variants["A3_Depth1_Corr_Base"]
    compare_fields = ("arch_type", "n_gcn_layers", "use_residual", "adj_type")

    single_diff_from_base = {
        "A3_Depth2_Corr",
        "A3_Depth3_Corr",
        "A3_Res1_Corr",
        "A3_Adj_Identity",
        "A3_Adj_PhysicalBlock",
        "A3_Adj_UniformFC",
        "A3_Adj_Learned",
    }
    for v_name in single_diff_from_base:
        diffs = [k for k in compare_fields if variants[v_name][k] != base[k]]
        assert len(diffs) == 1, f"{v_name} expected 1 diff from base, got {diffs}"

    # 2 layers + residual differs in 1 field from A3_Depth2_Corr (use_residual) and 1 from A3_Res1_Corr (n_gcn_layers)
    res2 = variants["A3_Res2_Corr"]
    assert sum(res2[k] != variants["A3_Depth2_Corr"][k] for k in compare_fields) == 1
    assert sum(res2[k] != variants["A3_Res1_Corr"][k] for k in compare_fields) == 1

    # Physical block adjacency connects ONLY (0,1), (2,3), (4,5) + self-loops -> symmetric norm = 0.5 on blocks
    phys = build_a3_static_adjacency("physical_block")
    assert np.allclose(np.diag(phys), 0.5)
    for u, v in PHYSICAL_APPROACH_PAIRS_0IDX:
        assert np.isclose(phys[u, v], 0.5) and np.isclose(phys[v, u], 0.5)
    assert np.isclose(phys[0, 2], 0.0) and np.isclose(phys[1, 4], 0.0)


def test_gate_non_vacuity_checks_pass() -> None:
    """Part G non-vacuity checks execute cleanly and confirm active GCN computation."""
    res = run_gate_non_vacuity(append_to_audit=False)
    assert res["non_vacuity_gate_passed"] is True
    assert res["native_pred_max_abs_diff_at_I"] < 1e-6
    assert res["native_swap_I_to_corr_mean_abs_delta"] > 1e-4


def test_v2_plan_commit_precedes_outputs_and_identity_matches_gru() -> None:
    """Verify v2/v3 plan commit ordering vs outputs and Identity == GRU_Only."""
    inf_file = PROJECT_ROOT / "results" / "inference_v2" / "pairwise_tests_extended.csv"
    if inf_file.exists():
        v2_line = subprocess.check_output(
            ["git", "log", "-n", "1", "--format=%H %ct", "--", "analysis_plan_v2.json"],
            cwd=PROJECT_ROOT,
            text=True,
        ).strip()
        assert v2_line, "analysis_plan_v2.json must be committed to git."
        v2_ts = int(v2_line.split()[1])
        for p in (
            inf_file,
            PROJECT_ROOT / "results" / "inference_v2" / "stratified_verdicts.csv",
            PROJECT_ROOT / "results" / "inference_v2" / "protocol_xy_side_by_side.csv",
            PROJECT_ROOT / "results" / "inference_v2" / "per_seed_sensitivity.csv",
        ):
            assert p.exists()
            assert p.stat().st_mtime >= v2_ts - 2, f"{p} predates analysis_plan_v2.json commit!"

    a3_file = PROJECT_ROOT / "results" / "a3" / "a3_predictions.parquet"
    if not a3_file.exists():
        pytest.skip("A3 / v3 outputs not generated yet.")

    v3_line = subprocess.check_output(
        ["git", "log", "-n", "1", "--format=%H %ct", "--", "analysis_plan_v3.json"],
        cwd=PROJECT_ROOT,
        text=True,
    ).strip()
    assert v3_line, "analysis_plan_v3.json must be committed to git before running v3 experiments."
    v3_ts = int(v3_line.split()[1])
    for p in (
        a3_file,
        PROJECT_ROOT / "results" / "a3" / "pairwise_tests_a3.csv",
        PROJECT_ROOT / "results" / "a3" / "a3_variant_summary.csv",
        PROJECT_ROOT / "results" / "a3" / "sliding_window_learning_curve.csv",
        PROJECT_ROOT / "results" / "inference_v2" / "tuning_sensitivity_n24.csv",
    ):
        assert p.exists(), f"Missing output: {p}"
        assert p.stat().st_mtime >= v3_ts - 2, f"{p} predates analysis_plan_v3.json commit!"

    # Verify Identity adjacency reproduces A3 GRU_Only_matched reference within 1e-6 on Test & OOF
    a3_preds = pd.read_parquet(a3_file)
    for scope in ("OOF_CV", "Test"):
        p_gru = a3_preds[(a3_preds["model"] == "A3_GRU_Only_ref") & (a3_preds["split_scope"] == scope)].sort_values(["seed", "timestamp", "horizon"])
        p_id = a3_preds[(a3_preds["model"] == "A3_Adj_Identity") & (a3_preds["split_scope"] == scope)].sort_values(["seed", "timestamp", "horizon"])
        assert np.allclose(p_gru["y_pred"].to_numpy(), p_id["y_pred"].to_numpy(), atol=1e-6)
