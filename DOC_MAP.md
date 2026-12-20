# Dissertation Structural & Revision Map (`DOC_MAP.md`)

**Source Document (Read-Only):** `Traffic_Flow_Project_Dissertation_Draft_v2.4.docx` (`306` paragraphs `P000–P305`, `10` tables `T00–T09`, `13` figures `Figure 1–Figure 13`).  
**Target Copy:** `Traffic_Flow_Project_Dissertation_Draft_v2.5.docx` (with OOXML tracked changes by `"Claude edit"` and Word comments).

---

## 1. Document Heading Outline

- **Front Matter:** Title & Author Block (`P000–P046`, date at `P042`), `CERTIFICATE` (`P048`), `ACKNOWLEDGEMENT` (`P051`), `Table of Contents` (`P056–P096`), `Revision History` (`P098`, `T00`)
- **`1. Introduction`** (`P100`)
  - `1.1 Purpose` (`P101–P103`)
  - `1.2 Document Conventions` (`P104–P107`)
  - `1.3 Intended Audience and Reading Suggestions` (`P108–P110`)
  - `1.4 Project Scope` (`P111–P115`, `Table 1` = `T01`)
- **`2. Overall Description`** (`P116`)
  - `2.1 Perspective` (`P117–P124`, `Figure 1` = `P122`, `Figure 2` = `P124`)
  - `2.2 Features` (`P125–P136`, `Figure 3` = `P134`, `Figure 4` = `P136`)
  - `2.3 User Classes and Characteristics` (`P137–P138`, `T02`)
  - `2.4 Requirement Specifications` (`P139–P145`)
  - `2.5 Design and Implementation Constraints` (`P146–P151`)
  - `2.6 User Documentation` (`P152–P153`)
  - `2.7 Assumptions and Dependencies` (`P154–P158`)
- **`3. System Features`** (`P159–P160`)
  - `3.1 Raw Data Ingestion and Leakage-Free Dataset Construction` (`P161–P171`)
  - `3.2 Multi-Horizon Forecasting and Spatial Ablation Benchmarking` (`P172–P183`)
  - `3.3 Historical-Only Sensor Freeze Detection and Paired-Camera Fallback` (`P184–P193`)
  - `3.4 Production Model Export and Shared Inference Service` (`P194–P203`)
  - `3.5 Prototype REST API and Interactive Visualization Dashboard` (`P204–P213`) -> *Moved to Engineering Prototype Appendix (`Step 5e`)*
  - `3.6 Prototype Forecast-Coupled Corridor Route Decision Support` (`P214–P222`) -> *Moved to Engineering Prototype Appendix (`Step 5e`)*
- **`4. External Interface Requirements`** (`P223`)
  - `4.1 User Interfaces` (`P224–P228`)
  - `4.2 Hardware Interfaces` (`P229–P230`)
  - `4.3 Software Interfaces` (`P231–P232`, `T03`)
  - `4.4 Communications Interfaces` (`P233–P234`)
- **`5. Other Nonfunctional Requirements`** (`P235`)
  - `5.1 Performance Requirements along with Testing Reports` (`P236–P237`)
    - `5.1.1 Evaluation Metrics and Experimental Protocol` (`P238–P239`)
    - *(New)* `Model Selection Protocol` (`Step 1b`)
    - `5.1.2 Unified Forecasting Benchmark Results` (`P240–P253`, `Table 2` = `T04`, `Table 3` = `T05`, `Figures 5–8`)
    - `5.1.3 Deep Learning and Spatial Graph Ablation Findings` (`P254–P258`, `Figure 9`)
    - `5.1.4 Spatial Feature Ablation and XGBoost Error Diagnostics` (`P259–P266`, `Table 4` = `T06`, `Figures 10–11`)
    - *(New)* `Equal-Protocol Comparison and Statistical Inference` (`Step 3`) & `GCN Architecture Ablation and Over-Smoothing Diagnostics` (`Step 4`)
    - `5.1.5 Sensor Reliability Audit and Stage 2.7.2 Fallback Results` (`P267–P274`, `Table 5` = `T07`, `Figures 12–13`)
    - `5.1.6 Fair-Comparison Disclosures and Study Limitations` (`P275–P278`, `Table 6` = `T08`) -> *Rewritten Limitations & Future Work (`Step 6`)* + *Final Claims Summary & Conclusions (`Step 4`)*
    - `5.1.7 Software Verification Testing Report` (`P279–P281`, `Table 7` = `T09`) -> *Updated `32 -> 48` pytest tests*
  - `5.2 Safety Requirements` (`P282–P283`)
  - `5.3 Security Requirements` (`P284–P285`)
  - `5.4 Software Quality Attributes` (`P286–P291`) -> *Moves Planned Future Work into Section `5.1.x` Future Work*
- **`6. References`** (`P292–P305`, `[1]–[13]`)
- *(New)* **`7. Engineering Prototype (Appendix — Unvalidated Demonstrator)`** (`Step 5e`: relocated Sections `3.5`, `3.6`, and unvalidated UI/API/LOS details)

---

## 2. Targeted Inventory of Items Requiring Revision

| Topic / Keyword | Document Locations (Paragraph / Table / Figure) | Current Claim in `v2.4` | Required Action (`Step 1–7`) |
|---|---|---|---|
| **Document Date & Version** | `P042` (`ByLine`), `T00` (`R04`), `P102`, `P114` | `19 December 2026`, `Version 2.4` | Replace date with `17 December 2026`; update version to `Version 2.5` + add `v2.5` row in Revision History (`Step 5f`) |
| **Headline Best Model (`0.0308`, `XGBoost_Exp_B`)** | `P113`, `P130`, `P179`, `P196`, `P200`, `P241`, `T04 R01`, `P244`, `T05 R01`, `P260`, `T06 R02`, `P264` | Presents `XGBoost_Exp_B_App1_App2` (`0.0308` Full MAE, `0.0299` Clean MAE) as best overall model selected via Validation MAE | `Step 1a–1e`: Disclose Test-set selection bias (`AUDIT.md`), insert `Model Selection Protocol`, elevate **`SARIMA` (`0.0394` Full Test MAE, `selection_lock.json` `da0b93d`)** as locked headline, label `0.0308` explicitly as earlier Test-selected/Val-tuned (`0.0332` CV-tuned descriptive), state CV top-5 indistinguishability, clarify production bundle `XGB_B` is an engineering choice |
| **Model Selection Protocol** | `P178–P182` (`REQ-6..REQ-10`), `P239`, `P240–P241` | Claims `XGBoost` tuned strictly on Val without Test leakage | `Step 1a–1b`: Correct `REQ-7` / `5.1.1` / `5.1.2` to note cross-ablation (`Exp B` vs `C`, where Val actually favored `Exp C` `0.04495` vs `0.04556`) and cross-family ranking leaked Test; add `Model Selection Protocol` subsection + Old-vs-Locked & CV Summary tables |
| **`Clean_Days_3d` / `Anomalous_Days_3d` Partition & Test Disclosures** | `P182`, `P203`, `P239`, `P241`, `T04`, `T06`, `T08 R01` | Presents Clean (`144`) vs Anomalous (`144`) as pre-defined evaluation subsets; notes Dec 16 `0.0017` Persistence MAE | `Step 2a–2d`: Disclose Test days seen prior to audit, post-hoc Clean/Anomalous split (`3` clean days -> very low power), all 3 freeze days falling in Test (`0` in Train/Val), and clean weekdays = Tue/Thu/Fri while only weekend Test day (`Dec 19` Sat) is anomalous |
| **XGBoost vs. DL & Equal-Protocol Inference** | `P241`, `T04`, `P255–P256`, `P276`, `T08` | Compares 34-day GBDT (`1` seed, rolling stats) against 28-day DL (`3` seeds, no rolling stats) and concludes GBDTs dominate all neural models | `Step 3a–3f, Step 4`: Insert `Equal-Protocol Comparison & Statistical Inference` section (Protocol X vs Y, `68` matched features, `N=6`, `5` seeds, `m=34/40` Holm, `P6 N=24` exploratory sensitivity + Word comment on remaining gap significance, `P5` disclosures, `LSTM_matched` vs `XGB_B` inconclusive post hoc, `XGB_B` vs `GRU/GCN_GRU` unsupported on `Folds 4–5`) |
| **"Over-smoothing" (`GCN_GRU` vs `GRU`)** | `P256` (`5.1.3`) | Claims GCN_GRU degrades accuracy due to spatial over-smoothing across a 3–6 node intersection | `Step 4`: State NOT supported as explanation of lower accuracy; present Gate non-vacuity (`Part G`), `A3` depth `1->3` collapse without Test MAE degradation (`0.1807->0.0017` var, `0.9098->0.9933` cos, `0.0447->0.0420` Test MAE; `26d` inconclusive), `UniformFC` pos control, `native` `0.0061` -> `matched` `0.0003` code table (`tested`/`untested`), mechanism untested |
| **"Approach 2 / Spatial Features Help" (`Exp B > Exp A`)** | `P133` (`T01 R06`), `P260` (`5.1.4`), `T06` | States Approach 2 (`Exp B`) improves accuracy (`0.0315 -> 0.0299` Clean) | `Step 4`: Re-state as **inconclusive** (`26d` `-0.00149`, $p=0.210$; `Test_6d` $p=1.0$), note `Val` favored `Exp_C` (`0.04495` vs `0.04556`), mark spatial structure **not supported** (`A3` `26d` & `Folds 4–5` vs `GRU_Only_ref`) |
| **"6-node vs. 3-node"** | `P119`, `P256` (`5.1.3`) | Concludes preserving 6 camera nodes improves Clean-Day accuracy (`0.0431` vs `0.0497`) | `Step 4`: Restrict to unequal old protocol only; note `3-node` DL was untested in equal-protocol A2/A3; mark **untested** under equal protocol |
| **"Trees Gain More from More Data"** | `P149`, `P276` / `T08 R05`, `P291` *(implicit `1,632 vs 1,344`)* + `docs` check | Attributes GBDT gap partly to `1,632 vs 1,344` rows (`+21.4%`) | `Step 4`: Add P7 sliding-window learning curve (`XGB_B` `0.0298` on last 14d vs `0.0315` on 34d; DL improves `10–29%` with more data; untested for significance, single window ending Nov 28, cause untested) |
| **Freeze Detector (`0` FP, `299 s`) & Dec 08 Fallback (`0.03079`)** | `P129`, `P156`, `P188–P193`, `P268–P270`, `T07` | Claims `0` FP & `299s` delay cleanly; states `Clean_Days_Exact` = `0.03079` MAE without specifying 38-feature Stage 2 model | `Step 5a–5c`: Clarify `0` FP / `299s` is partly by construction (same criterion defined clean days; delay = threshold − 1s) over only 3 Test events; state Dec 08 fallback is a single-day small un-CI'd change (`0.03913 -> 0.03793`); relabel `0.03079` explicitly as 38-feature Stage 2 `XGBoost` + add Word comment |
| **Approach 1 Camera Asymmetry (`r = 0.1403`)** | `P119`, `P256`, `P291` | Notes `r = 0.1403` to motivate 6-node DL | `Step 5d`: Add explicit limitation that averaging two nearly unrelated signals (`r = 0.1403`) weakens the averaged target; camera-level targets are future work |
| **Routing / HCM LOS / API / Dashboard** | `P103`, `P113`, `P130–P132`, `P151`, `P158`, `P164–P165`, `P196–P222`, `P226–P234`, `P282–P285`, `P291` | Includes Sections `3.5` & `3.6` in Chapter 3 and uses `"HCM-style LOS"` | `Step 5e`: Relocate `3.5` & `3.6` cleanly into Appendix A (`Engineering Prototype — Unvalidated Demonstrator`) via tracked changes; rename `"HCM-style LOS"` across document to `"illustrative normalized-density thresholds on [0, 1] (not HCM control-delay or density units)"` |
| **Limitations, Future Work & Quality Attributes** | `P149–P151`, `P278` (`5.1.6`), `P291` (`5.4`) | Short 5-item limitation list + 4 future items | `Step 6`: Consolidate into one complete, rigorous Limitations & Future Work section covering all 16 specified limitations and 8 future directions |
| **Software Verification (`32 -> 48` Tests)** | `P114`, `P267` (`T03`), `P280–P281` (`T09`), `P290` | Records `32/32` tests | Update to verified `48/48` pytest tests (adding `test_model_selection.py`, `test_equal_protocol.py`, `test_a3_and_inference_v2.py` invariants) |
| **Existing Figures (`Figures 5–10`, `1, 11`)** | `P122`, `P247, P249, P251, P253, P258, P263, P266` | Captions reflect old Test-selected ranking without warning | `Step 7`: Preserve images untouched; append caption note `(ranking produced under the earlier Test-selected protocol)` and attach Word comments flagging figure regeneration |
