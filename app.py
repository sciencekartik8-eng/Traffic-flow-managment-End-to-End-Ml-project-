"""Streamlit dashboard for Delhi urban traffic density forecasting and simulated routing."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any, Dict, Optional, Tuple

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.traffic_service import (
    ArtifactUnavailableError,
    DEFAULT_CONFIG_PATH,
    DatasetUnavailableError,
    RouteValidationError,
    TrafficIntelligenceService,
    VALID_HORIZONS_MINUTES,
    load_observation_dataset,
    load_service_config,
    resolve_evaluation_outputs,
    to_project_relative,
)

st.set_page_config(
    page_title="Delhi Urban Traffic Flow Intelligence",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
    .metric-card {
        background-color: #f8f9fa;
        border-radius: 10px;
        padding: 14px 16px;
        border-left: 5px solid #1f77b4;
        box-shadow: 0 2px 4px rgba(0, 0, 0, 0.05);
    }
    .status-badge {
        display: inline-block;
        padding: 4px 8px;
        border-radius: 4px;
        font-weight: 600;
        font-size: 0.82rem;
    }
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_resource
def load_production_service() -> Tuple[Optional[TrafficIntelligenceService], Optional[str]]:
    """Load the pre-trained production inference bundle strictly without training."""
    try:
        svc = TrafficIntelligenceService.from_config(config_path=DEFAULT_CONFIG_PATH)
        return svc, None
    except ArtifactUnavailableError as exc:
        return None, str(exc)
    except Exception as exc:
        return None, f"Unexpected error loading production model bundle: {exc}"


@st.cache_data
def load_canonical_observations() -> Tuple[Optional[pd.DataFrame], Optional[str], Optional[str]]:
    """Load canonical holdout observations for timestamp-based inference lookup."""
    try:
        df, path = load_observation_dataset(config_path=DEFAULT_CONFIG_PATH)
        return df, to_project_relative(path), None
    except DatasetUnavailableError as exc:
        return None, None, str(exc)
    except Exception as exc:
        return None, None, f"Unexpected error loading observation dataset: {exc}"


@st.cache_data
def load_offline_evaluation_table() -> Tuple[Optional[pd.DataFrame], Optional[Dict[str, Any]], Optional[str]]:
    """Load offline evaluation summary separately from live production inference."""
    try:
        cfg = load_service_config(DEFAULT_CONFIG_PATH)
        eval_paths = resolve_evaluation_outputs(cfg)
        summary_path = eval_paths["metrics_summary"]
        latest_run_path = eval_paths["latest_run"]
        if not summary_path.exists():
            return None, None, "Offline evaluation summary CSV not found under results/evaluation/."
        df = pd.read_csv(summary_path)
        latest_meta = (
            json.loads(latest_run_path.read_text(encoding="utf-8"))
            if latest_run_path.exists()
            else None
        )
        return df, latest_meta, to_project_relative(summary_path)
    except Exception as exc:
        return None, None, f"Could not load offline evaluation metrics: {exc}"


service, model_error = load_production_service()
features_df, dataset_rel_path, dataset_error = load_canonical_observations()
cfg_data = load_service_config(DEFAULT_CONFIG_PATH) if DEFAULT_CONFIG_PATH.exists() else {}

st.sidebar.title("Delhi Traffic Intelligence")
st.sidebar.caption("MSc Informatics Research Project | Shared Production Service")
st.sidebar.divider()

if model_error:
    st.title("Indian Urban Traffic Flow Prediction & Route Decision Support")
    st.error(
        f"**Production Model Unavailable**\n\n{model_error}\n\n"
        "This dashboard never trains models on startup. Generate the Train+Val production artifact first:\n"
        "```bash\npython -m src.export_pipeline --config configs/config.yaml\n```"
    )
    st.stop()

if dataset_error or features_df is None:
    st.title("Indian Urban Traffic Flow Prediction & Route Decision Support")
    st.error(
        f"**Observation Dataset Unavailable**\n\n{dataset_error}\n\n"
        "Run the reproducible data/evaluation pipeline to build canonical holdout splits:\n"
        "```bash\npython -m src.run_evaluation --config configs/config.yaml\n```"
    )
    st.stop()

assert service is not None

# Sidebar Timestamp & Routing Controls
st.sidebar.subheader("Observation Timestamp (IST)")
dataset_summary = service.get_dataset_summary(features_df)
date_labels = {
    item["date"]: f"{item['date']} ({'Clean' if item['status'] == 'clean' else 'Sensor Freeze'})"
    for item in dataset_summary["available_dates"]
}
available_dates = list(date_labels.keys())
default_date = "2020-12-18" if "2020-12-18" in available_dates else available_dates[-1]

selected_date = st.sidebar.selectbox(
    "Holdout Date:",
    options=available_dates,
    index=available_dates.index(default_date),
    format_func=lambda d: date_labels[d],
)
day_timestamps = features_df.index[features_df.index.strftime("%Y-%m-%d") == selected_date]
default_ts_idx = max(0, len(day_timestamps) - 10)
selected_time = st.sidebar.select_slider(
    "Observation Time (15-min intervals):",
    options=list(day_timestamps),
    value=day_timestamps[default_ts_idx],
    format_func=lambda x: x.strftime("%H:%M IST"),
)

st.sidebar.divider()
st.sidebar.subheader("Simulated Route Settings")
node_map = service.network_cfg["nodes"]
node_ids = list(node_map.keys())
origin_code = st.sidebar.selectbox(
    "Trip Origin:",
    options=node_ids,
    index=node_ids.index("A") if "A" in node_ids else 0,
    format_func=lambda n: f"{n} — {node_map[n]}",
)
dest_code = st.sidebar.selectbox(
    "Trip Destination:",
    options=node_ids,
    index=node_ids.index("D") if "D" in node_ids else len(node_ids) - 1,
    format_func=lambda n: f"{n} — {node_map[n]}",
)
routing_horizon = st.sidebar.selectbox(
    "Forecast Horizon for Routing:",
    options=list(VALID_HORIZONS_MINUTES),
    index=0,
    format_func=lambda m: f"t+{m} minutes ahead",
)

history_window = int(cfg_data.get("dashboard", {}).get("default_history_window", 12))
forecast_payload = service.forecast_for_timestamp(
    timestamp=selected_time,
    dataset_df=features_df,
    history_steps=history_window,
)
model_meta = forecast_payload["model_info"]
date_quality = forecast_payload["date_quality"]

route_payload: Optional[Dict[str, Any]] = None
route_error: Optional[str] = None
try:
    route_payload = service.recommend_route(
        origin=origin_code,
        destination=dest_code,
        horizon_minutes=routing_horizon,
        observation_timestamp=selected_time,
        dataset_df=features_df,
    )
except RouteValidationError as exc:
    route_error = str(exc)

# Header & Context Summary
st.title("Indian Urban Traffic Flow Prediction & Route Decision Support")
st.markdown(
    f"**Target Series:** `{forecast_payload['target_col']}` (`{forecast_payload['units']}`) | "
    f"**Observation Time:** `{forecast_payload['observation_timestamp']} {forecast_payload['timezone']}` | "
    f"**Production Model:** `{model_meta['model_name']}` (`{model_meta['n_features']}` features)"
)

ctx1, ctx2, ctx3 = st.columns([1, 1, 2])
with ctx1:
    st.metric(
        "Observed Density at t",
        f"{forecast_payload['observed_current_density']:.4f}",
        help="Proportional queue density [0, 1] observed at the selected origin timestamp.",
    )
with ctx2:
    st.metric(
        "Current Congestion State",
        forecast_payload["current_congestion_level"],
    )
with ctx3:
    if date_quality["status"] == "anomalous":
        st.warning(f"**{date_quality['label']} ({date_quality['date']}):** {date_quality['note']}")
    else:
        st.info(f"**{date_quality['label']} ({date_quality['date']}):** {date_quality['note']}")

# Section 1: Multi-Horizon Forecast Cards
st.subheader("1. Multi-Horizon Congestion Forecasts (15–60 Minutes Ahead)")
cols = st.columns(4)
color_map = {"green": "#28a745", "yellow": "#ffc107", "orange": "#fd7e14", "red": "#dc3545"}
current_val = float(forecast_payload["observed_current_density"])

for col, item in zip(cols, forecast_payload["forecasts"]):
    with col:
        badge_color = color_map.get(item["status_color"], "#6c757d")
        text_color = "#000" if item["status_color"] == "yellow" else "#fff"
        delta = item["predicted_density"] - current_val
        delta_sign = "+" if delta >= 0 else ""
        target_hhmm = pd.Timestamp(item["target_timestamp"]).strftime("%H:%M IST")
        st.markdown(
            f"""
        <div class="metric-card" style="border-left-color: {badge_color};">
            <div style="font-size: 0.9rem; font-weight: 600; color: #333;">
                t+{item['horizon_minutes']} min ({target_hhmm})
            </div>
            <div style="font-size: 1.75rem; font-weight: 700; margin: 4px 0; color: #111;">
                {item['predicted_density']:.4f}
                <span style="font-size: 0.85rem; font-weight: 400; color: #555;">density [0-1]</span>
            </div>
            <div style="font-size: 0.82rem; color: #444; margin-bottom: 6px;">
                Change vs t: <strong>{delta_sign}{delta:.4f}</strong>
            </div>
            <span class="status-badge" style="background-color: {badge_color}; color: {text_color};">
                {item['congestion_level']}
            </span>
        </div>
        """,
            unsafe_allow_html=True,
        )

thresholds = model_meta["congestion_thresholds"]
st.caption(
    f"Highway Capacity Manual LOS thresholds (density [0, 1]): "
    f"Free Flow < {thresholds['free_flow']:.2f} | "
    f"Moderate {thresholds['free_flow']:.2f}–{thresholds['moderate']:.2f} | "
    f"Heavy {thresholds['moderate']:.2f}–{thresholds['congested']:.2f} | "
    f"Severe ≥ {thresholds['congested']:.2f}."
)

tab1, tab2, tab3 = st.tabs(
    [
        "Route Recommendations (Simulated)",
        "Multi-Horizon Trajectory",
        "Model Details, Benchmarks & API",
    ]
)

with tab1:
    st.subheader("Dynamic Corridor Route Recommendation")
    st.warning(f"**Simulation Notice:** {service.network_cfg['simulated_disclaimer']}")

    if route_error:
        st.warning(f"**Route Selection Notice:** {route_error}")
    elif route_payload is not None:
        route_decision = route_payload["route"]
        r_col1, r_col2 = st.columns([1.2, 1])

        with r_col1:
            pos = {"A": (0.0, 1.0), "B": (2.0, 1.8), "C": (2.0, 0.2), "D": (4.0, 1.0)}
            fig_graph = go.Figure()

            for edge in route_decision["edge_details"]:
                u, v = edge["from"], edge["to"]
                if u not in pos or v not in pos:
                    continue
                x0, y0 = pos[u]
                x1, y1 = pos[v]
                is_best = edge["on_recommended_path"]
                fig_graph.add_trace(
                    go.Scatter(
                        x=[x0, x1, None],
                        y=[y0, y1, None],
                        mode="lines",
                        line=dict(
                            width=6 if is_best else 2.5,
                            color="#28a745" if is_best else "#adb5bd",
                        ),
                        hoverinfo="text",
                        text=(
                            f"<b>{u} → {v}: {edge['name']}</b><br>"
                            f"Length: {edge['length_km']:.2f} km<br>"
                            f"Effective Speed: {edge['effective_speed_kmh']:.1f} km/h "
                            f"(Base: {edge['base_speed_kmh']:.1f} km/h)<br>"
                            f"Estimated Time: {edge['travel_time_min']:.2f} min"
                        ),
                        showlegend=False,
                    )
                )

            for node_id, (x, y) in pos.items():
                is_endpoint = node_id in {origin_code, dest_code}
                fig_graph.add_trace(
                    go.Scatter(
                        x=[x],
                        y=[y],
                        mode="markers+text",
                        marker=dict(size=32, color="#dc3545" if is_endpoint else "#1f77b4"),
                        text=[f"<b>{node_id}</b>"],
                        textposition="middle center",
                        textfont=dict(color="white", size=14),
                        hoverinfo="text",
                        hovertext=f"Junction {node_id}: {node_map.get(node_id, node_id)}",
                        showlegend=False,
                    )
                )

            fig_graph.update_layout(
                title=f"Simulated Corridor Network (Recommended: {route_decision['recommended_path']})",
                xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                margin=dict(l=20, r=20, t=45, b=20),
                height=380,
                paper_bgcolor="#fafafa",
                plot_bgcolor="#fafafa",
            )
            st.plotly_chart(fig_graph, width="stretch")

        with r_col2:
            st.markdown("#### Recommended Path")
            st.success(
                f"**Path:** `{route_decision['recommended_path']}` "
                f"({route_decision['origin_label']} → {route_decision['destination_label']})"
            )
            st.metric(
                f"Estimated Travel Time (t+{route_decision['horizon_minutes']}m Bottleneck)",
                f"{route_decision['estimated_travel_time_min']:.2f} min",
            )
            st.info(
                f"**Forecast Input Used:** Approach 1 `t+{route_decision['horizon_minutes']} min` "
                f"density = `{route_decision['approach1_density_used']:.4f}` "
                f"(`{route_decision['approach1_congestion_level']}`)."
            )

            st.markdown("#### Alternative Directed Paths")
            if route_decision["alternatives"]:
                for alt in route_decision["alternatives"]:
                    st.warning(
                        f"**Alternative:** `{alt['path']}` — **{alt['travel_time_min']:.2f} min** "
                        f"(+{alt['delta_vs_recommended_min']:.2f} min slower)"
                    )
            else:
                st.caption("No alternative directed paths exist for this origin-destination pair.")

        edge_df = pd.DataFrame(route_decision["edge_details"]).rename(
            columns={
                "from": "From",
                "to": "To",
                "name": "Segment Name",
                "length_km": "Length (km)",
                "base_speed_kmh": "Free-Flow Speed (km/h)",
                "effective_speed_kmh": "Effective Speed (km/h)",
                "travel_time_min": "Travel Time (min)",
                "congestion_coupled": "Approach 1 Coupled",
                "on_recommended_path": "Selected",
            }
        )
        st.dataframe(edge_df, width="stretch", hide_index=True)

with tab2:
    st.subheader("Recent Observed History & 15–60 Minute Forecast Trajectory")

    hist_df = pd.DataFrame(forecast_payload["recent_history"])
    hist_times = pd.to_datetime(hist_df["timestamp"])
    hist_vals = hist_df["observed_density"].tolist()

    fc_df = pd.DataFrame(forecast_payload["forecasts"])
    future_times = pd.to_datetime(fc_df["target_timestamp"])
    future_vals = fc_df["predicted_density"].tolist()

    fig_traj = go.Figure()
    fig_traj.add_trace(
        go.Scatter(
            x=hist_times,
            y=hist_vals,
            mode="lines+markers",
            name="Observed Approach1_Queue (t-165m..t)",
            line=dict(color="#111111", width=2.5),
        )
    )
    fig_traj.add_trace(
        go.Scatter(
            x=[hist_times.iloc[-1]] + list(future_times),
            y=[hist_vals[-1]] + future_vals,
            mode="lines+markers",
            name="Forecast Horizon (t+15m..t+60m)",
            line=dict(color="#d62728", width=3, dash="dash"),
            marker=dict(size=9, symbol="diamond"),
        )
    )
    fig_traj.add_hrect(y0=0.0, y1=thresholds["free_flow"], fillcolor="green", opacity=0.08, line_width=0, annotation_text="Free Flow")
    fig_traj.add_hrect(y0=thresholds["free_flow"], y1=thresholds["moderate"], fillcolor="yellow", opacity=0.08, line_width=0, annotation_text="Moderate")
    fig_traj.add_hrect(y0=thresholds["moderate"], y1=thresholds["congested"], fillcolor="orange", opacity=0.08, line_width=0, annotation_text="Heavy")
    fig_traj.add_hrect(y0=thresholds["congested"], y1=1.0, fillcolor="red", opacity=0.08, line_width=0, annotation_text="Severe")

    fig_traj.update_layout(
        title=f"Approach 1 Queue Density Momentum & 1-Hour Projection ({forecast_payload['observation_timestamp']} IST)",
        xaxis_title="Timestamp (Asia/Kolkata IST)",
        yaxis_title="Proportional Queue Density [0, 1]",
        yaxis_range=[0.0, 1.0],
        height=410,
        margin=dict(l=20, r=20, t=45, b=20),
    )
    st.plotly_chart(fig_traj, width="stretch")

    fc_table = pd.DataFrame(
        [
            {
                "Horizon (min)": f"+{row['horizon_minutes']} min",
                "Target Timestamp (IST)": row["target_timestamp"],
                "Predicted Density [0, 1]": row["predicted_density"],
                "Delta vs Observed t": round(row["predicted_density"] - current_val, 4),
                "Congestion Level (LOS)": row["congestion_level"],
            }
            for row in forecast_payload["forecasts"]
        ]
    )
    st.dataframe(fc_table, width="stretch", hide_index=True)

with tab3:
    st.subheader("Production Model Details & Separate Offline Benchmarks")

    m_col1, m_col2 = st.columns(2)
    with m_col1:
        st.markdown("#### Active Production Model Artifact")
        st.json(
            {
                "model_name": model_meta["model_name"],
                "export_run_id": model_meta["run_id"],
                "bundle_path": model_meta["bundle_path"],
                "manifest_path": model_meta["manifest_path"],
                "training_rows": model_meta["training_rows"],
                "training_date_range": model_meta["training_date_range"],
                "test_excluded": model_meta["test_excluded"],
                "n_features": model_meta["n_features"],
                "horizons_minutes": model_meta["horizons_minutes"],
                "hyperparameters": model_meta["hyperparameters"],
                "auto_training_on_startup": False,
                "observation_dataset": dataset_rel_path,
            }
        )
    with m_col2:
        st.markdown("#### FastAPI Backend Endpoints")
        st.markdown(
            "Both this dashboard and the REST API share `src.traffic_service.TrafficIntelligenceService`.\n\n"
            "Launch the API from the project root:\n"
            "```bash\npython -m uvicorn src.api.app:app --host 127.0.0.1 --port 8000\n```\n"
            "- `GET /health` — Readiness & production artifact availability\n"
            "- `GET /status` — Loaded model provenance, dataset bounds & simulated network metadata\n"
            "- `GET /timestamps` — Available holdout IST timestamps (`?date=YYYY-MM-DD`)\n"
            "- `POST /forecast` — 15/30/45/60m forecasts via `observation_timestamp` or 28 `features`\n"
            "- `POST /route` — Forecast-coupled Dijkstra route recommendation on the simulated corridor"
        )

    st.divider()
    st.markdown("#### Offline Chronological Holdout Benchmark Results (Read-Only from `results/evaluation/`)")
    eval_df, latest_run_meta, eval_source_msg = load_offline_evaluation_table()
    if eval_df is not None:
        run_note = (
            f"Run ID: `{latest_run_meta['latest_run_id']}`"
            if latest_run_meta and "latest_run_id" in latest_run_meta
            else "Saved evaluation summary"
        )
        st.caption(
            f"Source: `{eval_source_msg}` ({run_note}). Kept separate from live production inference."
        )
        full_eval = eval_df[eval_df["subset"] == "Full_Test_6d"][
            ["model", "model_family", "n_seeds", "mae", "mae_std", "rmse", "wmape", "smape"]
        ].sort_values("mae")
        st.dataframe(full_eval.round(4), width="stretch", hide_index=True)
    else:
        st.warning(f"{eval_source_msg} Run `python -m src.run_evaluation --config configs/config.yaml`.")

st.divider()
st.caption(
    "Delhi Traffic Flow Prediction Project | MSc Informatics | "
    "Inference uses pre-trained artifacts/production/ bundle; corridor routing is a simulated prototype."
)
