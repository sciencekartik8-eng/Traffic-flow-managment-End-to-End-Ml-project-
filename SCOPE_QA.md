# MSc Examination Board — Viva Scope Attack & Honest Defence (`SCOPE_QA.md`)

**Rules of Engagement:** Every defence answer below uses **only verified evidence** from the repository and `Traffic_Flow_Project_Dissertation_Draft_v2.5.docx`. Zero invented numbers, zero spin, and zero bluffs.

---

### Question 1 (Theme: Why This Problem)
**Examiner Question:** *"You open Section 1.4 (`v2.5 P144`) and `README.md:33` by contrasting heterogeneous Indian traffic against Western highway benchmarks like California PeMS—yet you never test PeMS, never measure vehicle classes, and only have one junction. Why did you frame this as an Indian-heterogeneity study instead of a generic small-sample time-series exercise?"*

- **Weakness Targeted:** Problem-motivation mismatch; claiming domain-specific heterogeneity insight without a comparative or vehicle-class-disaggregated experiment.
- **Best Honest Answer (Repo Evidence Only):**
  "We cannot claim a comparative test against Western highway datasets such as PeMS—no lane-disciplined dataset or vehicle-class breakdown exists in our repository (`v2.5 P340` item 1). What the IIT Delhi Traffic Density Dataset (`[1]`, `README.md:35-41`) uniquely provides is video-derived spatial occupancy (`QueueDensity` and `StopDensity` in `[0, 1]`) rather than loop-detector counts or speeds, recorded at one 3-approach signalized intersection in New Delhi. That physical setup creates two verified empirical properties we *did* measure: severe front-vs-back camera asymmetry on Approach 1 (`r = 0.1403` Queue, `0.0419` Stop; `v2.5 P151`) and prolonged hardware freezes (`3` of `6` Test days; `reports/raw_data_audit/raw_data_quality_daily_summary.csv:36-41`). In hindsight, the framing should state that this is a single-intersection video-density case study rather than claiming generalizable heterogeneity findings across Indian cities (`v2.5 P340` item 1)."
- **Answer to Avoid:**
  "Because Indian traffic is chaotic and PeMS is lane-disciplined, our results prove that GNNs fail in Indian traffic conditions." *(False: you never compared Indian vs. Western data, and you only observed one junction.)*

---

### Question 2 (Theme: Why GCN at All)
**Examiner Question:** *"You have six cameras on a single three-approach intersection and zero cross-approach topology diagram in the entire repository (`COMPARISON_AUDIT.md:61`). Why on earth did you put a Graph Convolutional Network on six co-located cameras with 1,344 training rows?"*

- **Weakness Targeted:** Problem-method misfit; forcing fashionable GNN literature (`[4]–[7]`) onto a problem with no spatial network and tiny sample size (`12,676` params vs. `1,344` Train rows in native `SpatialGCNGRU`, `PPTX Slide 10`).
- **Best Honest Answer (Repo Evidence Only):**
  "Initially, the legacy prototype (`notebooks/legacy/build_graph.ipynb:71-76`) constructed a `3x3` Pearson-correlation adjacency heuristically across approaches, and `Stage 2.8` (`src/stage2_8_spatial_models.py:50-71`) extended that to `6` camera nodes to test whether correlation-weighted message passing improved over a temporal-only `GRU` (`[4]`, `[7]`). As `COMPARISON_AUDIT.md:61` and `analysis_plan_v2.json:486` explicitly record, no physical cross-approach turning-movement topology exists in the dataset—only same-approach camera pairs `[(1,2), (3,4), (5,6)]`. Our subsequent pre-registered `A3` ablation (`src/a3_gcn_ablation.py`, `v2.5 Table 11`) tested correlation, physical-block, identity, and learned symmetric adjacencies against `A3_GRU_Only_ref`: zero GCN variant outperformed the non-graph `GRU` on `26d` or `Folds 4–5`, and the learned adjacency converged to near-identity (`0.996–0.998` diagonal in `results/a3/a3_learned_adjacency.csv`). So the empirical evidence proves a GCN was unnecessary here—the graph inductive bias added no value once 68 matched features were provided (`v2.5 P344`)."
- **Answer to Avoid:**
  "Because intersections are naturally graphs and GCN-GRU is state-of-the-art for spatiotemporal traffic forecasting." *(Avoid buzzwords and do not defend an architecture whose own learned adjacency collapsed to the identity matrix.)*

---

### Question 3 (Theme: Why One Intersection)
**Examiner Question:** *"You have one intersection, 40 non-consecutive days with a 37-day gap, 6 Test days, and only 3 clean Test days—all of them weekdays (`v2.5 P271`). What generalizable conclusion can an MSc board possibly draw from `n = 3` clean days?"*

- **Weakness Targeted:** External validity and severe underpowering (`Clean_3d` minimum two-sided Wilcoxon `p = 0.25`, `docs/a3_and_inference_patch.md:167`).
- **Best Honest Answer (Repo Evidence Only):**
  "None at the city-wide or multi-intersection level, and `n = 3` clean days cannot support standalone hypothesis tests (`v2.5 P271`, `P309`). That is why `v2.5` explicitly classifies `Clean_Days_3d` as a low-power, post-hoc descriptive partition (`REQ-10`, `P271`) and moves primary statistical inference to whole-day block bootstrapping over `OOF_plus_Test_26d` (`n = 26` distinct days, `1,248` origins) and `OOF_Folds4_5_8d` (`n = 8` late CV days, `384` origins; `P309`, `results/inference_v2/stratified_verdicts.csv`). Even with `n = 26` days, within-day autocorrelation (`rho_1 = 0.54–0.96`; `docs/equal_protocol_comparison.md:72`) leaves most top-model comparisons `inconclusive`. Therefore, the scope of generalization is strictly bounded to a single-site, single-season case study (`Sep–Dec 2020`, weekday-dominated clean test), not multi-site generalization (`v2.5 P340`)."
- **Answer to Avoid:**
  "With 48 intervals per day we had 144 clean Test samples and 1,920 total rows, which is enough for deep learning and statistical testing." *(Row-level independence is false when within-day `rho_1` averages `~0.71`; an examiner will fail you for confusing rows with independent days.)*

---

### Question 4 (Theme: Why the Averaged Target)
**Examiner Question:** *"Your own audit (`README.md:83`, `v2.5 P151`) shows that Cameras 1 and 2 on Approach 1 correlate at `r = 0.1403` for QueueDensity and `0.0419` for StopDensity. Yet your entire pipeline forecasts their arithmetic mean `Approach1_Queue`. Isn't the target itself scientifically invalid?"*

- **Weakness Targeted:** Core target-validity defect; averaging two nearly orthogonal directional signals (`Cam 1` front-facing vs. `Cam 2` back-facing) dilutes the prediction task.
- **Best Honest Answer (Repo Evidence Only):**
  "Yes, averaging two nearly uncorrelated signals (`r = 0.1403`) is a genuine structural defect of the target definition (`v2.5 P151`, `P340` item 13). It was inherited from the initial approach-level framing (`Approach1_Queue = (QueueDensity1 + QueueDensity2)/2`, `configs/config.yaml:29`, `scripts/ingest_delhi.py`) before the camera-correlation audit revealed that Approach 1 behaves completely differently from Approach 2 (`r = 0.8260`; `README.md:81`). Notice that in the unequal `Stage 2.8/2.9` runs, preserving 6 camera-level inputs improved Clean-Day `LSTM` (`0.0431` vs `0.0497` 3-node; `v2.5 T06`), and under Protocol X `XGBoost_6Cam` (`0.0307` ensemble) matched `Exp_B` (`0.0314`; `protocol_xy_side_by_side.csv:2-3`)—though `3-node` vs `6-node` DL was not tested under equal protocols (`T17 R05`). The honest conclusion is that forecasting `Cam 1` and `Cam 2` separately is the highest-priority fix (`v2.5 P341` item 1), and all current metrics apply strictly to the averaged approach target."
- **Answer to Avoid:**
  "Averaging the two cameras reduces sensor noise on Approach 1 and gives a cleaner signal." *(False when `r = 0.1403` and `0.0419`: averaging unrelated front and rear streams destroys directional information rather than denoising a common signal.)*

---

### Question 5 (Theme: Why the Engineering Prototype)
**Examiner Question:** *"Why are there over 2,400 lines of FastAPI, Streamlit, LOS bands, and Dijkstra routing on a fake 4-node graph (`src/traffic_service.py`, `src/api/app.py`, `app.py`) inside a small-sample forecasting thesis? Did you build a web app to hide weak forecasting results?"*

- **Weakness Targeted:** Severe scope creep; engineering demo displacing research depth and carrying unvalidated `"decision support"` / `"HCM LOS"` language.
- **Best Honest Answer (Repo Evidence Only):**
  "The dissertation follows the department's Semester-III Software Requirements Specification (`SRS`) template (`v2.5 P135`), which led us to build an end-to-end serving prototype alongside the research pipeline (`src/export_pipeline.py`, `src/traffic_service.py`, `src/api/app.py`, `app.py`). However, the `4`-node corridor graph (`A->C->D` vs `A->B->D`) and linear speed-density slope (`0.75`) in `configs/config.yaml:168-182` are uncalibrated synthetic constants (`validated_against_real_travel_times: false`, `src/traffic_service.py:624`), and the `<0.20 / 0.45 / 0.65` thresholds are illustrative normalized-density bands rather than HCM control-delay units (`v2.5 P190`). That is why `v2.5` explicitly relocated Sections `3.5–3.6` to `Appendix A — Unvalidated Demonstrator` (`P372–P392`) and excluded them from all evaluated scientific claims (`P373`). Looking at the project critically, `Section 3.4` (`REQ-16..19`) and the Title's *"Route Decision-Support Prototype"* (`P001`) should also be stripped from the core research scope."
- **Answer to Avoid:**
  "The routing engine turns our forecasts into actionable real-world travel-time optimization for Delhi commuters." *(Completely false: `src/traffic_service.py:624` hardcodes `validated_against_real_travel_times: false`.)*

---

### Question 6 (Theme: What the Project Contributes)
**Examiner Question:** *"You didn't invent a new algorithm, your graph model lost or tied, your routing is fake, and your best model is off-the-shelf `SARIMA` from `statsmodels`. What, specifically, is your MSc contribution beyond `pip install` and data cleaning?"*

- **Weakness Targeted:** Low methodological novelty (Level 2/5) and risk that the thesis reads like a software bug-fix log rather than MSc research.
- **Best Honest Answer (Repo Evidence Only):**
  "We explicitly do **not** claim a novel forecasting architecture (`v2.5 P344`). The project's contribution is empirical and methodological at the evaluation-protocol level on an under-studied video-density regime: (1) we diagnosed and eliminated five concrete leakage and alignment failures (`0`-step target leakage, cross-gap positional shifts, full-dataset scaling/graphs, open-loop `702`-step SARIMA, and hard-coded plots; `v2.5 P152`) and caught Test-selection bias where `Exp_B` beat `Exp_C` on Test despite losing Validation (`0.04556` vs `0.04495`; `AUDIT.md:11`); (2) we demonstrated empirically—via pre-registered `68`-feature parity (`analysis_plan.json`) and whole-day block bootstraps (`n=26`)—that apparent `XGBoost` dominance over `LSTM` and apparent `GCN-GRU` over-smoothing in earlier runs were largely artifacts of unequal training sizes (`34d` vs `28d`) and missing rolling features (`v2.5 Tables 7–8, 12, 15`); and (3) we established a clean negative result that correlation and block-based `GCN-GRU` variants (`1–3` layers) do not outperform a matched non-graph `GRU` on this `40`-day junction (`results/a3/pairwise_tests_a3.csv`)."
- **Answer to Avoid:**
  "We built a novel leakage-free spatiotemporal deep learning and intelligent traffic routing framework." *(Overstates novelty, ignores negative GCN result, and resurrects unvalidated routing.)*

---

### Question 7 (Theme: What Was NOT Shown)
**Examiner Question:** *"Give me a straight, unfiltered list of what your experiments tried to show or motivate, and actually failed to establish."*

- **Weakness Targeted:** Intellectual honesty check—testing whether the candidate knows the boundary between `IMPLEMENTED` and `DEMONSTRATED`.
- **Best Honest Answer (Repo Evidence Only):**
  "Based on `v2.5 Table 15` (`P342`), `P340`, and `Appendix A` (`P373`), eight things were **not** shown: (1) `XGBoost` beating all deep models (`XGB_B vs LSTM_6Node_matched` is `inconclusive` across `26d`, `Folds 4–5`, and `Test_6d`, and `XGB_B vs GRU/GCN_GRU matched` is `inconclusive` on `Folds 4–5`; `stratified_verdicts.csv`); (2) that Approach 2 or camera-level features improve accuracy (`XGB_B vs XGB_A` `p=0.210` on `26d`, `XGB_B vs XGB_6Cam` `p=1.0`; `T17 R04`); (3) that `6-node` outperforms `3-node` under equal protocols (`3-node` DL was excluded from `A2/A3`; `P296`); (4) that graph structure helps (`0` `A3` variant beats `A3_GRU_Only_ref` on `26d` or `Folds 4–5`; `P326`); (5) the exact mechanism of the *native* `GRU > GCN_GRU` gap when rolling context is absent (`T14 R03`); (6) that `"trees gain more from more data"` (retired by `P7` sliding window, `P321`, which itself lacks significance tests); (7) out-of-sample validity of the `300s` freeze detector (`3` Test events, circular clean-day threshold) or `Dec 08` fallback (`1` day, no CI; `P331`); and (8) any validation of LOS bands, API latency, or Dijkstra travel times (`P373`)."
- **Answer to Avoid:**
  "Only city-wide GPS routing and multi-intersection scaling remain unvalidated; the forecasting and reliability results are fully proven." *(False—`Table 15` disproves or marks inconclusive 7 of 8 core comparative claims.)*

---

### Question 8 (Theme: What You Would Cut With Another Month)
**Examiner Question:** *"Suppose you had one more month and I forced you to cut half the scope of this project before resubmission. What goes on the chopping block and why?"*

- **Weakness Targeted:** Ability to distinguish core scientific work from scope creep and unvalidated clutter.
- **Best Honest Answer (Repo Evidence Only):**
  "First, I would cut the entire downstream engineering/routing wrapper from the dissertation—the synthetic 4-node Dijkstra router (`REQ-24..26`), illustrative density/LOS bands (`REQ-19`), FastAPI service (`REQ-20..22`), Streamlit dashboard (`app.py`), and the mismatched `XGBoost_Exp_B` production export (`REQ-16`)—removing `~2,456` lines of unvalidated prototype code from the thesis narrative (`src/traffic_service.py`, `src/api/`, `app.py`, `src/export_pipeline.py`). Second, I would remove the superseded Test-selected Stage 2/2.5 `0.0308` tables and stale `Figures 5–10` (`eval_20261214_002821_b3e854`) from the main results, keeping `AUDIT.md` as a concise 1-paragraph protocol note rather than reproducing old flawed tables alongside new ones. Third, I would cut the un-tested exploratory `P6 (N=24)` and single-anchor `P7` sub-studies unless formal bootstrap CIs are computed for them."
- **Answer to Avoid:**
  "I wouldn't cut anything because everything in the repo is tested by 48 pytest checks." *(Pytest tests software invariants and schema parity—not scientific validity, target validity, or travel-time accuracy.)*

---

### Question 9 (Theme: What You Would Add With Another Month)
**Examiner Question:** *"And with that same extra month, what ONE or TWO pieces of new work would actually fix the scientific defects—without creating new scope creep?"*

- **Weakness Targeted:** Prioritization—knowing that `Cam 1 / Cam 2` targets and synthetic fault validation matter far more than adding Transformers (`STICformer`) or another city.
- **Best Honest Answer (Repo Evidence Only):**
  "First—and highest priority—I would disaggregate the target (`v2.5 P341` item 1) and run the selection-clean CV and Protocol X comparison separately on `QueueDensity1` (front-facing) and `QueueDensity2` (back-facing) using data already in `data/interim/reproduced/delhi_15min_density.parquet`, eliminating the `r = 0.1403` averaging defect (`P151`). Second, if the freeze detector is retained in the thesis, I would run controlled synthetic fault injection across the `34` clean Train+Val days (`P341` item 2)—injecting plateaus of `60s` to `3600s` into `Cam 6` and `Cam 3/4`—so detection precision, false-positive rate, and paired-camera fallback MAE gain have multi-day statistical confidence intervals rather than `n=1` day (`Dec 08`) and a circular clean-day threshold (`P331`). I would explicitly *not* add Transformers (`[6]`) or synthetic routing enhancements."
- **Answer to Avoid:**
  "I would add STICformer, DSSA-TCN, conformal intervals, live RTSP camera streaming, and a 20-node OSM road network." *(Classic scope-creep trap—adding heavy architectures onto `1,344` rows and building more unvalidated infrastructure.)*

---

### Question 10 (Theme: Why Should a Committee Trust a Negative Result)
**Examiner Question:** *"Your headline findings are now mostly `inconclusive` or negative—`GCN` doesn't help, `Approach 2` doesn't help, `XGBoost` doesn't beat `LSTM_matched`. How do we know your negative result isn't just incompetence—bad hyperparameters, a buggy GCN implementation, or under-trained neural nets?"*

- **Weakness Targeted:** Distinguishing a genuine null/negative empirical result from broken code or unfair baselines.
- **Best Honest Answer (Repo Evidence Only):**
  "We verified three concrete safeguards against implementation bugs and unfair handicaps, while openly reporting one remaining optimization caveat:
  1. **No GCN implementation bug (`Part G` & Step 2 Gate, `COMPARISON_AUDIT.md:40-60`):** Setting $A = I_6$ in `SpatialGCNGRU` and `AblationGCNGRUNet` reproduces `TemporalOnlyGRU` / `A3_GRU_Only_ref` to `0.0000` (`max |diff| = 0.00e+00`) across all `5` folds $\times$ `5` seeds; forward/backward hooks verify `gcn_lin` executes with non-zero gradients (`‖∇W‖ = 0.1172`); and swapping $I_6 \to \hat{A}_{\text{corr}}$ shifts fixed-batch predictions by `0.0620` (native) and `0.0389` (matched) MAE.
  2. **Diagnostic sensitivity (`A3` positive control, `v2.5 P326`):** `A3_Adj_UniformFC` produces total embedding collapse (`var = 3.7e-15`, `cos = 1.0000`) and statistically degrades `26d` MAE (`+0.00308`, `Holm p = 0.003`), proving our diagnostics detect destructive graph smoothing—yet `A3_Adj_Learned` stays near identity (`0.996–0.998` diag) and still fails to beat `A3_GRU_Only_ref`.
  3. **Feature & data parity (`Protocol X`, `docs/equal_protocol_comparison.md:10-18`):** Giving DL the exact `68` engineered features and `34` days drops `LSTM_6Node_matched` from `0.0550` to `0.0377` (`0.0354` ens)—statistically indistinguishable from `XGBoost_Exp_B` (`p=0.853` on `26d`)—proving the DL pipeline works.
  **Honest caveat:** As disclosed in `v2.5 P315` and `P318`, equal `N=6` trials over a wider DL grid (`864` vs `720`) and fixing `34`-day refit epochs to the CV median left `GRU_6Node_matched` under-tuned (`N=24` dropped its Test MAE `0.0510 -> 0.0429`), so we claim only that correlation/block GCNs offered no demonstrated gain in this regime, not a universal impossibility theorem."
- **Answer to Avoid:**
  "Because our code passed 48 unit tests and PyTorch converged smoothly." *(Passing unit tests does not rule out under-tuning or broken gradients—cite `Part G`, `UniformFC` positive control, `A3_Adj_Learned`, and `LSTM_6Node_matched` hitting `0.0354`.)*

---

### Question 11 (Theme: What Changed After the Audit — Strength vs. Instability)
**Examiner Question:** *"You changed your headline winner from `XGBoost_Exp_B` (`0.0308`) to `SARIMA` (`0.0394`), rewrote your analysis plan three times (`v1`, `v2`, `v3`), and overturned four core conclusions in `v2.5`. Is that rigorous science, or a sign of an unstable, last-minute project scrambling after seeing the Test set?"*

- **Weakness Targeted:** Post-hoc remediation credibility; `AUDIT.md` admits the 6 Test days (`Dec 08–19`) were already seen before `A1` (`v2.5 P271`), and `analysis_plan_v2.json` added post-hoc pairs (`LSTM_matched`, `Persistence vs TimeOfDay`).
- **Best Honest Answer (Repo Evidence Only):**
  "Candidly, it is **both**: it reveals serious initial instability in the pre-audit methodology (`v2.4`), and a disciplined attempt in `v2.5` to contain—not erase—that damage. As `v2.5 P271` explicitly discloses, the `6` Test days (`2020-12-08..19`) were already observed prior to `A1`, so locking `SARIMA` in `selection_lock.json` (`da0b93d`) and pre-registering `analysis_plan.json` (`7ab6149`) are **bias mitigations, not a pristine blinded holdout**. Where `v2` extended the plan (`ef93d68`), every added `LSTM_6Node_matched` comparison is explicitly flagged `"post-hoc extension"` in `analysis_plan_v2.json:422-464` and `v2.5 Table 8`, and `v2` vs `v3` (`1d9da50`) changed zero hypotheses—only metadata after fixing a `NameError` at `src/a3_gcn_ablation.py:615` before any `results/a3/` output existed (`docs/a3_and_inference_patch.md:5`). That said, an examiner is right to note that `v2.5` is a corrective audit of a flawed earlier draft rather than a clean pre-registered study from day one."
- **Answer to Avoid:**
  "Our results are completely free of Test leakage and pre-registered from the start." *(False: `v2.5 P271` explicitly admits Test days were seen prior to `A1`, and `Clean_3d` was defined post hoc.)*

---

### Question 12 (Extra Scope Attack: Missing Abstract, RQs, and Conclusion)
**Examiner Question:** *"Where is your Abstract, where are your Research Questions, and where is your Conclusion chapter in `Traffic_Flow_Project_Dissertation_Draft_v2.5.docx`? Why did you put `RQ1–RQ3` on Slide 4 of your presentation when they don't exist in your dissertation?"*

- **Weakness Targeted:** Template misuse (forcing an MSc empirical thesis into a Software Requirements Specification [`SRS`] document without an Abstract, RQs, or Conclusion) and slide-vs-document mismatch.
- **Best Honest Answer (Repo Evidence Only):**
  "`Traffic_Flow_Project_Dissertation_Draft_v2.5.docx` followed the department's Semester-III SRS dissertation template (`P135`, `P137`), which structures Chapters 1–5 around system requirements (`REQ-1..REQ-26`) and places research synthesis inside Section `5.1.9` (`P344`) rather than standalone Abstract, Research Questions, and Conclusion sections. During oral presentation preparation (`Traffic_Flow_MSc_Presentation.pptx` Slides 2, 4, 18), we summarized the work using standard academic Abstract, `RQ1–RQ3`, and Conclusion sections—and unfortunately left those out of `v2.5.docx` (while also leaving the `PPTX` un-updated after `A1/A2/A4/A3`). That is a clear structural defect in the document that must be fixed by inserting the rewritten Abstract, explicit single Research Question, and Conclusion into the dissertation."
- **Answer to Avoid:**
  "The SRS template doesn't allow research questions or an abstract." *(False: Chapter 1 can easily hold an Abstract and explicit Research Questions, and `P344` already proves prose synthesis was inserted into Section 5.1.9.)*

---

### Question 13 (Extra Scope Attack: Production Bundle vs. Locked CV Winner)
**Examiner Question:** *"You tell the board that `SARIMA` (`0.0394`) won your selection-clean CV (`selection_lock.json`), yet `REQ-16` (`P232`) and `artifacts/production/traffic_service_bundle.joblib` deploy `XGBoost_Exp_B_App1_App2` with the exact Stage 2.5 Test-selected hyperparameters (`n_estimators=150, max_depth=4`). Aren't you still secretly using the Test-selected winner?"*

- **Weakness Targeted:** Contradiction between research conclusion (`SARIMA` #1) and deployed artifact (`XGB_B`), plus `Stage 3.0` (`Figure 11`) diagnosing `XGB_B`.
- **Best Honest Answer (Repo Evidence Only):**
  "That is a genuine inconsistency in the repository. `AUDIT.md:10,28` established that `configs/config.yaml:151-156` and `src/export_pipeline.py:66-75` locked `XGBoost_Exp_B_App1_App2` (`n_estimators=150, max_depth=4`) after Stage 2.5 Test ablation (`0.0308`), even though `Exp_C` beat `Exp_B` on Validation (`0.04495` vs `0.04556`). During the `A1` remediation, `export_pipeline.py` was left unchanged solely to avoid breaking `tests/test_api_and_service.py` and the 28-feature API schema (`docs/model_selection_protocol.md:62`), and `v2.5 P277` explicitly warns that the production bundle is *not* the selection-clean CV winner. Scientifically, retaining a Test-selected model in `Section 3.4` (`REQ-16`) and `Figure 11` inside the main body weakens the `A1` lock; the clean fix is to move `Section 3.4` and `Figure 11` into `Appendix A` (or re-export `SARIMA` / CV-tuned `XGB_B` if the service is kept)."
- **Answer to Avoid:**
  "XGBoost_Exp_B is practically tied with SARIMA on CV (`0.0443` vs `0.0429`) and faster in production, so it's really the true best model." *(Appealing to Test-set superiority after locking `SARIMA` violates `A1`, and `XGB_B`'s `150/depth=4` config was not even its CV modal choice [`selection_lock.json:158-182`].)*

---

### Question 14 (Extra Scope Attack: Circular Freeze Detector & Single-Day Fallback)
**Examiner Question:** *"Explain how `0` false positives across `37` clean days (`v2.5 P331`) is not completely circular when those `37` clean days were defined by having constant runs of `<= 2` seconds, and why a `0.0012` MAE change on one day (`Dec 08`) without confidence intervals deserves a section in your thesis."*

- **Weakness Targeted:** Circular evaluation of `Stage 2.7` (`FREEZE_THRESHOLD_SEC = 300`) and single-day (`n=1`, `48` rows) empirical weakness of `Stage 2.7.2` fallback.
- **Best Honest Answer (Repo Evidence Only):**
  "It *is* partly true by construction—`v2.5 P188` and `P331` explicitly disclose that the `37` clean days had `max_run_len <= 2` seconds (`reports/raw_data_audit/raw_data_quality_daily_summary.csv`), so any threshold above `2` seconds yields `0` false positives by definition, and the `299`-second trigger latency is algebraically `FREEZE_THRESHOLD_SEC - 1`. Likewise, paired-camera fallback could be quantified on only **one** single-camera freeze day (`2020-12-08`, `48` rows; `0.03913 -> 0.03793` MAE on the superseded 38-feature Stage 2 `XGBoost` model with no confidence interval), because the other two freeze days (`Dec 16`, `Dec 19`) froze both cameras in a pair (`P331`, `T15`). Without synthetic fault injection (`P341` item 2), Stage 2.7/2.7.2 is a raw-data quality audit and preliminary engineering heuristic, not a statistically validated fault-tolerance contribution."
- **Answer to Avoid:**
  "Our backward freeze detector achieved 100% accuracy and 0% false positives in production testing." *(Unacceptable circular overclaim over 3 Test events.)*

---

### Question 15 (Extra Scope Attack: Repo, Slides, and Embedded Figures Out of Sync)
**Examiner Question:** *"I opened your `README.md`, your `Traffic_Flow_MSc_Presentation.pptx`, and `Figures 5–10` in your `v2.5` dissertation. Every single one of them still says `XGBoost_Exp_B` (`0.0308`) won, `Approach 2` helped, and `GCN_GRU` suffered from over-smoothing. Which document are we supposed to examine?"*

- **Weakness Targeted:** Version-control / deliverable incoherence—leaving stale primary claims in `README.md`, `evaluation_report.md`, `PPTX`, and embedded dissertation PNGs after `v2.5` retracted them.
- **Best Honest Answer (Repo Evidence Only):**
  "`Traffic_Flow_Project_Dissertation_Draft_v2.5.docx` text—specifically Sections `5.1.2`, `5.1.6`, `5.1.7`, and `Table 15` (`P342`)—supersedes all earlier claims (`v2.5 P338`). However, the audit evidence confirms a real deliverable mismatch: in `v2.5.docx`, `Figures 5–10` were kept as unmodified images from `eval_20261214_002821_b3e854` with disclaimer captions and Word comments (`Comments #636–#656`), while `README.md`, `results/reports/evaluation_report.md`, and `Traffic_Flow_MSc_Presentation.pptx` were not yet updated after `A1/A2/A4/A3` (only `results/figures/latest/` and `v2.5_recent_only.docx` began regenerating Figures 5–10). There is no excuse for submitting contradictory files; before examination, `Figures 5–10` in `v2.5.docx`, `README.md`, and `PPTX` must be regenerated and aligned strictly with `selection_lock.json` (`SARIMA` `0.0394`) and `Table 15`."
- **Answer to Avoid:**
  "Look at `README.md` or the slides—they summarize the main clean-day wins clearly." *(If you point an examiner back to `README.md` or `PPTX`, you endorse Test-leaked `0.0308` and refuted `over-smoothing` claims, contradicting your own `v2.5` dissertation.)*
