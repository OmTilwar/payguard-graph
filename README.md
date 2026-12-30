# PayGuard-Graph

**Heterogeneous Fraud Detection (SQL Causal Features + Pure-PyTorch GraphSAGE), GraphRAG vs. Dense RAG Ablation, MCP Tool Server, Grounded 2-Agent Investigator, and Merchant-Tier Fairness Audit.**

> **Honesty / Data Provenance:** Out of the box, this repository runs reproducibly on a deterministic **synthetic heterogeneous transaction graph** (`data.py:generate_synthetic_transactions`) with planted collusion rings, shared-device mule groups, velocity bursts, and card-testing sequences. Never report synthetic numbers as real Kaggle/production outcomes. To evaluate on real Kaggle data, download **IEEE-CIS Fraud Detection** (`train_transaction.csv` + optional `train_identity.csv`) into `data/raw/` and pass `--ieee-csv`.

## Architecture

```
Transactions (Synthetic CSV or Kaggle IEEE-CIS)
   │
   ├──► SQL Causal Feature Store (SQLite CTEs + LAG + rolling 24h/7d windows)
   │       └──► Tabular MLP Baseline (strict time-based train/val/test split)
   │       └──► Pure-PyTorch 2-Layer GraphSAGE (label-free account–merchant–device topology)
   │               └──► Temperature Scaling Calibration (ECE / Brier)
   │               └──► Merchant-Tier Fairness Audit (Equalized Odds / Per-Tier FPR Calibration)
   │
   ├──► GraphRAG Retriever (2-hop entity expansion vs. Dense TF-IDF text-only baseline)
   │
   └──► MCP JSON-RPC 2.0 Tool Server (sql_velocity_check, graph_neighborhood_lookup, score_transaction, retrieve_policy_evidence)
           └──► 2-Agent Grounded Investigator (EvidenceGatherer -> RiskSynthesizer -> GroundingVerifier)
```

## Quickstart

```powershell
# Run full benchmark (writes artifacts/results.json + artifacts/plots/*.png)
$env:PYTHONPATH="src"
python -m payguard_graph.cli run --out-dir artifacts --seed 42

# Run on real Kaggle IEEE-CIS CSVs
python -m payguard_graph.cli run --out-dir artifacts_ieee --ieee-csv data/raw/train_transaction.csv --identity-csv data/raw/train_identity.csv

# Run automated tests
python -m unittest discover -s tests -v
```

## Modules

| File | Responsibility |
|---|---|
| `src/payguard_graph/data.py` | Synthetic heterogeneous graph generator + IEEE-CIS Kaggle CSV loader |
| `src/payguard_graph/features.py` | Causal SQL window feature store (zero future leakage) + chronological split |
| `src/payguard_graph/graph.py` | Undirected account–merchant–device graph, GraphSAGE tensors, k-hop expansion |
| `src/payguard_graph/models.py` | `TabularMLP` baseline, pure-PyTorch `SAGEConv` / `FraudGraphSAGE`, temperature scaling |
| `src/payguard_graph/metrics.py` | Exact PR-AUC, ROC-AUC, Recall@1%/5% FPR, ECE, merchant-tier fairness calibration |
| `src/payguard_graph/graphrag.py` | TF-IDF dense baseline vs. 2-hop GraphRAG retriever + multi-hop query benchmark |
| `src/payguard_graph/mcp_server.py` | MCP-compliant JSON-RPC 2.0 (`initialize`, `tools/list`, `tools/call`, stdio server) |
| `src/payguard_graph/agents.py` | `EvidenceGatherer -> RiskSynthesizer -> GroundingVerifier` (blocks ungrounded IDs) |
| `src/payguard_graph/plots.py` | Matplotlib ablation & fairness audit figures |
| `tests/test_payguard_graph.py` | Temporal-leakage test, SQL causality test, GraphRAG, MCP, grounding & training tests |

## Benchmark Results (Verified — Full Kaggle IEEE-CIS Dataset, 590,540 Rows)

Run: `python -m payguard_graph.cli run --out-dir artifacts_ieee_full --ieee-csv data/raw/train_transaction.csv --identity-csv data/raw/train_identity.csv --max-rows 0 --seed 42` (`artifacts_ieee_full/results.json`).

- **Dataset:** **590,540** chronological transactions (`3.50%` fraud rate), strict time split `383,851 train / 88,581 val / 118,108 test` (`4,064` test positives).
- **Entity Graph:** **`83,121` nodes**, **`288,222` edges** (account–merchant–device, deterministic MD5 IDs; `67,733` nodes in `G_train`).
- **Inductive vs. Transductive check:** In **Inductive** mode, scalers, node features, and the training graph (`G_train`) use strictly `<= train_end` (zero val/test edges in training); val uses `<= val_end`; test uses rolling unlabeled history up to `test_end`. SQL features are strictly causal (`max_diff: 0.0` vs. correlated SQLite window query).

| Model | PR-AUC | ROC-AUC | Recall@1% FPR | Recall@5% FPR | ECE | Brier |
|---|---|---|---|---|---|---|
| Tabular MLP (17 causal SQL features) | 0.1233 | 0.7780 | 0.0640 (6.40%) | 0.2857 (28.57%) | 0.1406 | 0.0894 |
| **GraphSAGE Inductive (train-only `G_train`)** | **0.1419** | **0.7914** | **0.0903 (9.03%)** | **0.3019 (30.19%)** | 0.1536 | 0.0975 |
| GraphSAGE Transductive (masked labels) | 0.1415 | 0.7923 | 0.0915 (9.15%) | 0.3019 (30.19%) | 0.1436 | 0.0914 |
| **Delta (Inductive − Tabular)** | **+0.0186** | **+0.0134** | **+2.63 pts** | **+1.62 pts** | +0.0130 | +0.0081 |

**Merchant-Tier Fairness Audit (`target_fpr = 3.0%`, Inductive GraphSAGE, `118,108` test txns):**

| Tier | Global Thresh (`0.8303`) FPR | Calibrated FPR | Global TPR | Calibrated TPR |
|---|---|---|---|---|
| `enterprise` (≥ $250) | 4.24% | **3.52%** | 25.57% | 22.96% |
| `micro` (< $50) | 4.65% | **3.51%** | 27.82% | 21.53% |
| `mid` ($50–$249) | 2.80% | **3.67%** | 20.91% | 24.53% |
| **Cross-Tier Gap** | **1.85 pts** | **0.16 pts** | **6.91 pts** | **3.00 pts** |

*Per-tier threshold calibration cut the cross-tier FPR gap by **91.4%** (`1.85 → 0.16 pts`) and the TPR gap by **56.6%** (`6.91 → 3.00 pts`).*

- **Agent Grounding Audit:** `40/40` top-risk test investigations passed grounding verification (`0` ungrounded entity/txn IDs).
- **Plots:** `artifacts_ieee_full/plots/model_ablation.png`, `artifacts_ieee_full/plots/fairness_fpr.png`.
- **GraphRAG Memo Ablation:** Raw IEEE-CIS CSVs contain no memo text column, so the GraphRAG-vs-TF-IDF retrieval suite runs on the synthetic memo corpus (`artifacts/results.json`).

### Official Kaggle Late Submissions (`ieee-fraud-detection`, `506,691` test rows)

| Version | Pipeline | Local Val ROC-AUC | Kaggle Public ROC-AUC | Kaggle Private ROC-AUC |
|---|---|---|---|---|
| v1 (`scripts/make_kaggle_submission.py`) | Inductive `GraphSAGE` + 17 causal SQL features (no `V`/`C`/`M` cols) | `0.8013` *(15% time holdout)* | `0.833761` | `0.786601` |
| **v2 (`scripts/train_ieee_lgbm_graph.py`)** | **6-fold `GroupKFold(DT_M)` `LightGBM` (`490` features: raw + `D_n` + `uid` + freq/agg) blended with `LightGBM + GraphSAGE` (`+49` graph feats)** | **`0.92854` OOF** *(PR-AUC `0.67261`)* | **`0.935284` (`+0.1015`)** | **`0.898286` (`+0.1117`)** |

**v2 Future-Month Holdout Ablation (`Month 17`: `89,326` rows, `3,114` frauds, labels strictly `< 17`):**
* Standalone `GraphSAGE`: `0.78828` ROC-AUC
* Pure `LightGBM` (`490` features): `0.92720` ROC-AUC (`0.63306` PR-AUC)
* **`LightGBM + GraphSAGE` (`490 + 49` features):** **`0.93044` ROC-AUC (`+0.00324`)** — `sage_48` (GraphSAGE risk score) ranked **#4 most important feature by gain (`90,593`)**, behind only `uid`, `card1_addr1`, and `V258`.
* Holdout blend (`0.25` pure + `0.75` GraphSAGE-LGB): **`0.93089` ROC-AUC (`+0.00369`)**.
* **Plot:** `artifacts_ieee_v2/plots/v2_ablation.png`.

*Note: All scores are post-deadline Kaggle Late Submissions (no medal/rank claimed). `uid` and `card1_addr1` are treated as high-cardinality categoricals; dropping raw ID categoricals in favor of pure out-of-fold target/frequency encodings is the natural v3 step to shrink the Public→Private temporal drift gap (`0.9353 → 0.8983`).*
