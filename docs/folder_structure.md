# Project Folder Structure

```text
Traffic flow project/
├── app.py                              # Streamlit demonstrator (reads artifacts/production & results/evaluation)
├── requirements.txt                    # Python package dependencies
├── README.md                           # Main thesis & reproducibility documentation
├── configs/
│   └── config.yaml                     # Central paths, split ratios, model hyperparameters, and logging settings
├── scripts/                            # CLI ingestion and data inspection utilities
│   ├── ingest_delhi.py                 # Raw 1-second CSVs -> 15-min interim parquet
│   ├── data_inspection.py              # Raw schema verification
│   └── one_day_aggregation.py          # Single-day 15-min aggregation check
├── src/                                # Pure Python source modules
│   ├── build_forecasting_dataset.py    # Canonical 38-feature, 4-horizon dataset builder
│   ├── split_forecasting_dataset.py    # Day-grouped 28/6/6 chronological splitter
│   ├── benchmark_baselines.py          # Stage 2: Persistence, Ridge, RandomForest, XGBoost
│   ├── stage2_5_ablation.py            # Stage 2.5: Spatial feature ablation (Exp A/B/C)
│   ├── stage2_6_evaluation.py          # Stage 2.6: Full / Clean / Anomalous subset evaluator
│   ├── stage2_7_reliability.py         # Stage 2.7: Backward 300s freeze detector & camera fallback
│   ├── stage2_7_2_correction.py        # Stage 2.7.2: Corrected 4-day & aggregation policy audit
│   ├── stage2_8_spatial_models.py      # Stage 2.8: Train-only correlation GCN-GRU (3-Node / 6-Node)
│   ├── stage2_9_temporal_ablation.py   # Stage 2.9: Controlled multi-seed GRU-Only baseline
│   ├── stage3_0_xgboost_diagnostics.py # Stage 3.0: Residual, day-wise, density-band diagnostics
│   ├── run_evaluation.py               # Master end-to-end reproducible runner (with RunLogger)
│   ├── visualize_results.py            # Generates comparison figures strictly from saved results/
│   ├── export_pipeline.py              # Exports production model bundle to artifacts/production/
│   ├── traffic_service.py              # Shared production inference & simulated Dijkstra routing service
│   ├── evaluate.py                     # Zero-safe metric suite (MAE, RMSE, WMAPE, sMAPE)
│   ├── api/                            # FastAPI REST backend sharing TrafficIntelligenceService
│   │   ├── __init__.py
│   │   ├── app.py                      # /health, /status, /timestamps, /forecast, /route endpoints
│   │   └── schemas.py                  # Pydantic v2 request/response and JSON error schemas
│   ├── models/
│   │   ├── baseline.py                 # Naive, SeasonalNaive, MovingAverage, Ridge wrappers
│   │   ├── train_lstm.py               # Leakage-free multi-horizon LSTM (3-Node & 6-Node)
│   │   └── train_sarima.py             # Train+Val SARIMAX with causal rolling Kalman extend()
│   └── utils/
│       ├── __init__.py                 # YAML config loader, seed helper, basic logger
│       ├── run_logger.py               # Configurable run logger (logs/, JSONL events, run_summary.json)
│       └── service_logger.py           # Non-sensitive API request & failure logger (logs/api_*.log)
├── notebooks/                          # Interactive Jupyter notebooks (separated from src/)
│   ├── 01_eda.ipynb
│   ├── 02_evaluate_multihorizon.ipynb
│   ├── 03_traffic_services.ipynb
│   └── legacy/                         # Preserved early prototypes (with leakage notices)
│       ├── train_baselines.ipynb
│       ├── build_graph.ipynb
│       └── train_stgcn.ipynb
├── tests/                              # Automated unit & integration test suite (pytest -v)
├── docs/                               # Audit inventories and structural documentation
│   ├── previous_artifacts_inventory.md
│   └── folder_structure.md
├── data/
│   ├── external/DelhiTrafficDensityDataset/  # 40 raw 1-second daily CSVs
│   ├── interim/                        # Preserved legacy interim + reproduced/15m parquet
│   └── processed/                      # Preserved legacy splits + reproduced/ canonical splits
├── artifacts/                          # Model artifacts (separate from evaluation outputs)
│   ├── production/                     # Production bundle + manifest (Train+Val Exp B XGBoost)
│   └── evaluation_models/<run_id>/     # Per-run evaluation-fitted models (.joblib, adjacencies, logs)
├── results/                            # Verified, shareable evaluation outputs
│   ├── runs/<run_id>/                  # Self-contained run snapshot (config, summary, preds, metrics, figs, report, logs)
│   ├── evaluation/                     # Latest verified predictions, metrics CSVs, disclosures, latest_run.json
│   ├── figures/                        # Latest regenerated comparison figures
│   └── reports/                        # Latest generated Markdown evaluation report
├── logs/                               # Global & per-run `.log` and `_events.jsonl` trace logs
├── checkpoints/                        # Preserved untouched legacy checkpoint folder
└── reports/                            # Preserved untouched legacy reports & stage outputs
```
