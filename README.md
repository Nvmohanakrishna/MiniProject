# Intelligent Drug Repurposing Using Knowledge Graphs, Graph Neural Networks, and Explainable Artificial Intelligence

A B.Tech third-year research project that predicts potential new therapeutic uses (repurposing candidates) for existing drugs by combining the **PrimeKG** biomedical knowledge graph, classical machine learning classifiers, a **Relational Graph Convolutional Network (R-GCN)**, **Explainable AI (XAI)** with real counterfactual feature-perturbation analysis, and an interactive **8-step web dashboard** alongside a **Streamlit** training/report dashboard.

> **Research Disclaimer:** All predictions, rankings, and safety summaries produced by this project are **computational research outputs only** — they are **not** confirmed medical diagnoses, prescriptions, or clinical treatment recommendations. Exact `mg` dosages are intentionally not fabricated; always consult a licensed doctor or pharmacist.

---

## Table of Contents
- [Abstract](#abstract)
- [Introduction](#introduction)
- [Problem Statement](#problem-statement)
- [Objectives](#objectives)
- [Existing System vs Proposed System](#existing-system-vs-proposed-system)
- [Technologies Used](#technologies-used)
- [Project Structure](#project-structure)
- [Dataset Descriptions](#dataset-descriptions)
- [System Architecture](#system-architecture)
- [Methodology](#methodology)
- [Knowledge Graph Explanation](#knowledge-graph-explanation)
- [GNN (R-GCN) Architecture](#gnn-r-gcn-architecture)
- [Link Prediction](#link-prediction)
- [Explainable AI (XAI) & Counterfactual Sensitivity](#explainable-ai-xai--counterfactual-sensitivity)
- [Model Training Procedure](#model-training-procedure)
- [Actual Evaluation Results](#actual-evaluation-results)
- [Installation Instructions](#installation-instructions)
- [Execution Commands](#execution-commands)
- [Conclusion](#conclusion)
- [Future Enhancements](#future-enhancements)
- [References](#references)

---

## Abstract
Traditional de novo drug discovery takes 10–15 years and billions of dollars with high failure rates. **Drug repurposing** identifies new indications for already-approved drugs, substantially reducing development risk and cost. This project constructs an end-to-end, evidence-aware pipeline on **PrimeKG** (129,375 biomedical nodes including 7,957 drugs and 17,080 diseases), engineering 25 leakage-free biological graph features and training five classical ML models plus a PyTorch **R-GCN** link predictor. An interactive Starlette web application and Streamlit dashboard expose ranked predictions, interactive knowledge graphs, R-GCN training curves, **Novelty Detection**, **Ensemble Uncertainty**, **Target Diversity Analysis**, **Counterfactual Explainability**, and a **Top 20 Drugs Safety Check**.

## Introduction
Biomedical entities—drugs, diseases, genes/proteins, biological pathways, and adverse effects—form a complex heterogeneous network. Analyzing isolated drug–disease tables misses crucial multi-hop biological evidence (e.g., `drug → target protein → PPI neighbor → disease gene → pathway`). By framing repurposing as **link prediction** on a biomedical **Knowledge Graph** and pairing predictions with **Explainable AI**, researchers can prioritize biologically grounded candidates transparently.

## Problem Statement
1. Manual discovery of new drug–disease indications across thousands of compounds and diseases is intractable.
2. Black-box prediction scores lack biological justification, uncertainty estimates, and sensitivity checks.
3. Unchecked hub-protein reliance can inflate rankings without diverse mechanistic support.
4. Many student repurposing demos omit evaluation against leakage-free splits and honest data-availability reporting for safety/dosage fields.

## Objectives
- Discover, inspect, clean, and preprocess the **PrimeKG** biomedical knowledge graph automatically.
- Engineer leakage-free drug–disease biological graph features without train/test contamination.
- Train and compare **R-GCN** (Graph Neural Network) against 5 classical ML baselines (`HistGradientBoosting`, `RandomForest`, `ExtraTrees`, `MLPClassifier`, `LogisticRegression`) on identical splits.
- Integrate **Explainable AI** (biological reasoning, shared targets/pathways, ensemble uncertainty, target diversity alerts, and counterfactual perturbation analysis).
- Deliver a working, interactive **8-step web dashboard** (`app.py`) and **Streamlit ML report dashboard** (`streamlit_app.py`).

## Existing System vs Proposed System

| Aspect | Existing / Baseline Approaches | Proposed System |
| :--- | :--- | :--- |
| Representation | Flat tables or single-relation graphs | Heterogeneous **PrimeKG** biomedical Knowledge Graph |
| Prediction Models | Single baseline classifier | **R-GCN** + 5 classical ML models on shared leakage-free splits |
| Explainability | Black-box probability score only | Biological reasoning + **Counterfactual sensitivity** + feature importances |
| Reliability | No uncertainty or bias checks | **Tree-ensemble uncertainty**, **Novelty detection**, **Hub-protein alert** |
| Safety Transparency | Omitted or unverified claims | Real PrimeKG `drug_effect` & `contraindication` + explicit missing-data notice |
| Interface | Static notebooks | Interactive **Starlette web dashboard** + **Streamlit training report** |

## Technologies Used
- **Language:** Python 3.11
- **Machine Learning & Data:** `scikit-learn`, `pandas`, `numpy`, `joblib`, `networkx`
- **Deep Learning / GNN:** `PyTorch` (`torch`) — custom Relational Graph Convolutional Network (`src/rgcn_model.py`)
- **Web Backend & UI:** `Starlette`, `Uvicorn`, HTML5, CSS3, Vanilla JavaScript (SVG Knowledge Graphs & Curves)
- **Analytics Dashboard:** `Streamlit`, `Matplotlib`
- **Version Control:** Git & GitHub

## Project Structure
Existing working module paths are preserved so every script, model, and dashboard runs directly without broken imports:

```text
MiniProject/
├── README.md
├── requirements.txt
├── .gitignore
├── app.py                              # Starlette web backend & API (port 8000)
├── streamlit_app.py                    # Streamlit predictor & auto-ML report dashboard (port 8501)
├── train_all.py                        # End-to-end auto-discovery, training & IST reporting CLI
│
├── ml/                                 # Core inference, feature engineering & KG store
│   ├── __init__.py
│   ├── kg_data.py                      # PrimeKG loader & subgraph extractor
│   ├── features.py                     # 25 leakage-free biological graph features
│   ├── train.py                        # Model training -> artifacts/
│   └── predict.py                      # Predictions, XAI, counterfactuals, safety & Top 20 checks
│
├── src/                                # Automatic discovery, R-GCN, safety dataset & dosage module
│   ├── __init__.py
│   ├── automatic_dataset_discovery.py
│   ├── dataset_analyzer.py
│   ├── automatic_preprocessing.py
│   ├── automatic_feature_engineering.py
│   ├── automatic_ml_generator.py
│   ├── automatic_ml_trainer.py
│   ├── automatic_ml_evaluator.py
│   ├── ml_report_generator.py
│   ├── rgcn_model.py                   # PyTorch R-GCN link predictor
│   ├── training_logger.py              # IST timestamped logger
│   ├── build_top20_dataset.py          # Generates DATA/top20_drugs_safety_dataset.csv
│   └── age_dosage_guide.py             # CLI age-group safety & dosing-protocol guidance module
│
├── web/                                # Interactive 8-step single-screen web dashboard
│   ├── index.html
│   ├── styles.css
│   └── app.js
│
├── DATA/                               # PrimeKG datasets + Top 20 safety CSV (see DATA/README.md)
│   ├── README.md
│   ├── nodes.csv
│   ├── drug_features.csv
│   ├── kg_grouped_diseases.csv
│   ├── kg_grouped_diseases_bert_map.csv
│   └── top20_drugs_safety_dataset.csv
│
├── cleaned_data/                       # Preprocessed CSV outputs
├── models/                             # Saved classical ML (.joblib) & R-GCN (.pt) checkpoints
├── artifacts/                          # Active predictor bundle, metrics, ROC/PR curves & top predictions
├── results/                            # Evaluation JSON/CSV reports & comparison chart PNG
├── generated_ml/                       # Auto-generated reusable training scripts & pipeline config
└── logs/                               # Timestamped execution logs (training_history.log)
```

## Dataset Descriptions
Primary biomedical source: **PrimeKG** (Precision Medicine Knowledge Graph, Chandak et al., *Scientific Data* 2023):
- **Total Nodes:** `129,375` (`7,957` drugs, `17,080` diseases, genes/proteins, pathways, phenotypes, etc.)
- **Link Prediction Pairs:** `9,388` positive indication pairs + `9,388` negative sampled pairs (`18,776` total)
- **Train / Validation / Test Split:** `13,143` / `2,816` / `2,817`
- **Additional Safety Reference CSV:** `DATA/top20_drugs_safety_dataset.csv` — combines real PrimeKG `drug_effect` side effects and `mayo_symptoms` with non-prescriptive educational drug-class safety guidance for the 20 richest drugs in PrimeKG (see [DATA/README.md](DATA/README.md)).

> **Note on Large Raw CSV Files:** Six PrimeKG files exceed GitHub's 100 MB per-file limit (`kg.csv`, `kg_raw.csv`, `kg_giant.csv`, `kg_grouped.csv`, `edges.csv`, `disease_features.csv`) and are excluded via `.gitignore`. See [DATA/README.md](DATA/README.md) to download them from the official Harvard Dataverse source.

## System Architecture

```mermaid
flowchart LR
    A["PrimeKG CSVs & Top-20 Safety CSV"] --> B["Data Cleaning & Preprocessing"]
    B --> C["In-Memory Knowledge Graph Store"]
    C --> D["Leakage-Free Feature Engineering (25 Features)"]
    C --> E["R-GCN Link Predictor (PyTorch)"]
    D --> F["Classical ML Models (RF, HGB, ET, MLP, LR)"]
    E --> G["Evaluation & Ranking (ROC-AUC, PR-AUC, MRR, Hits@K)"]
    F --> G
    F --> H["XAI, Uncertainty, Novelty & Counterfactual Engine"]
    G --> I["Starlette 8-Step Web Dashboard & Streamlit App"]
    H --> I
```

## Methodology
1. **Biomedical Dataset Collection:** Automated discovery and suitability analysis of PrimeKG CSV files (`src/automatic_dataset_discovery.py`, `src/dataset_analyzer.py`).
2. **Data Cleaning and Preprocessing:** Deduplication, normalization, and missing-value handling saved to `cleaned_data/` (`src/automatic_preprocessing.py`).
3. **Knowledge Graph Construction:** Directed biological adjacency maps for `drug_protein`, `disease_protein`, `protein_protein`, `pathway_protein`, `indication`, `off-label use`, `contraindication`, and `drug_effect` (`ml/kg_data.py`).
4. **Graph Neural Network Model Development:** Custom PyTorch **R-GCN** with relation-specific message passing and link-prediction scoring trained over 20 epochs (`src/rgcn_model.py`).
5. **Drug–Disease Link Prediction:** Leakage-free 25-feature representation (`ml/features.py`) trained across 5 classical classifiers and compared directly with R-GCN.
6. **Explainable AI Integration:** Direct target overlap, 2-hop PPI paths, shared biological pathways, tree-ensemble uncertainty, hub-protein diversity checks, novelty categorization, and **feature-perturbation counterfactual analysis** (`ml/predict.py`).
7. **Drug Repurposing Prediction:** Real-time `Drug → Top K Diseases` and `Disease → Top K Drugs` ranking via `POST /api/predict-drug` and `POST /api/predict`.
8. **Dashboard Visualization:** Interactive **8-step single-screen web dashboard** (`Login` → `Enter Drug Name` → `Predicted Diseases` → `Knowledge Graph` → `Graph Neural Networks (R-GCN)` → `Safety & Age-Based Dosage` → `Top 20 Drugs Check (TRUE / FALSE)` → `Explainable AI (XAI)`) plus `streamlit_app.py`.

## Knowledge Graph Explanation
The Knowledge Graph connects heterogeneous biomedical entities using typed relations:
- **Drug (Blue) ↔ Gene/Protein (Green):** `drug_protein`
- **Disease (Red) ↔ Gene/Protein (Green):** `disease_protein`
- **Protein ↔ Protein:** `protein_protein` (supports 2-hop PPI bridge discovery)
- **Protein ↔ Pathway (Purple):** `pathway_protein`
- **Drug ↔ Disease:** `indication`, `off-label use`, `contraindication`
- **Drug ↔ Adverse Effect:** `drug_effect` (`129,568` edges)

## GNN (R-GCN) Architecture
`src/rgcn_model.py` implements a **Relational Graph Convolutional Network (R-GCN)** operating over typed edges in PrimeKG:
- Learns node embeddings by aggregating neighbor representations separately per relation type.
- Trained for **20 epochs** (`21.23s` logged run time) optimizing binary cross-entropy link-prediction loss with validation ROC-AUC / PR-AUC tracking per epoch (`results/training_summary.json`).
- Checkpoint saved at `models/rgcn_model.pt` (`6.05 MB`).

## Link Prediction
Each `(drug, disease)` candidate pair is evaluated using **25 leakage-free biological graph features** (`ml/features.py`), including:
- Direct shared protein count & Jaccard similarity
- 2-hop protein–protein interaction (PPI) bridge counts
- Shared biological pathway count & Jaccard similarity
- Node degrees strictly computed on the training split
- Drug & disease target-profile / pathway similarity scores
- Physicochemical drug properties (`molecular_weight`, `tpsa`, `clogp`, `has_chem_props`)

## Explainable AI (XAI) & Counterfactual Sensitivity
For every predicted drug–disease pair, the system provides:
- **Biological Reasoning:** Numbered explanations covering shared proteins, 2-hop PPI bridges, pathways, target-profile similarity, and KG status.
- **Counterfactual Sensitivity (`POST /api/explain-counterfactual`):** Zeroes out each feature group (`Direct Target Protein Overlap`, `2-Hop PPI Network Bridges`, `Shared Biological Pathways`, `Drug Target-Profile Similarity`, `Disease Network Similarity`) inside the trained `RandomForest` model to measure the exact probability shift (`Δ %`) and detect whether removing that evidence flips the prediction.
- **Uncertainty & Agreement:** Tree-ensemble standard deviation (`std`) and `%` voting agreement across `RandomForest` estimators.
- **Novelty Detection:** Separates `Known Association` (`indication`), `Previously Reported` (`off-label use`), `New Model Candidate`, and `Contraindicated`.
- **Target Diversity Analysis:** Detects hub-protein over-reliance when a single protein dominates ≥60% of predicted diseases.
- **Automated Research Report:** Downloadable JSON report summarizing predictions, diversity analysis, and counterfactuals.

## Model Training Procedure
Run the complete automated pipeline (dataset discovery, suitability report, preprocessing, feature engineering, classical ML + R-GCN training, evaluation, and IST-timestamped reporting):

```powershell
python train_all.py
```

Optional flags:
- `--epochs 20` — number of R-GCN training epochs
- `--neg-ratio 1` — negative sampling ratio
- `--force` — force full retraining instead of resuming checkpoints
- `--skip-rgcn` — train classical ML models only

## Actual Evaluation Results
Held-out test set metrics directly from [`results/automatic_ml_comparison.csv`](results/automatic_ml_comparison.csv) (`2,817` test pairs, `200` ranking queries × `100` candidates):

| Model | Train (s) | Test Acc | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | MRR | Hits@1 | Hits@10 | Hits@50 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **HistGradientBoosting** | 1.32 | 89.78% | 94.52% | 84.45% | 89.20% | 96.11% | 96.78% | 0.7125 | 64.5% | 85.0% | 97.0% |
| **RandomForest** *(active)* | 1.29 | 89.60% | 94.85% | 83.74% | 88.95% | 96.05% | 96.79% | 0.7373 | 67.5% | 85.0% | 98.5% |
| **ExtraTrees** | 0.65 | 88.43% | 95.62% | 80.54% | 87.43% | 95.22% | 96.13% | 0.7393 | 67.0% | 87.0% | 96.5% |
| **MLPClassifier** | 2.51 | 87.79% | 93.18% | 81.53% | 86.97% | 93.63% | 94.89% | 0.7032 | 63.0% | 82.5% | 95.0% |
| **LogisticRegression** | 0.16 | 86.72% | 92.94% | 79.47% | 85.68% | 92.80% | 94.42% | 0.6745 | 59.0% | 82.5% | 94.5% |
| **R-GCN (GNN)** | 21.23 | 80.19% | 83.62% | 75.07% | 79.12% | 87.85% | 88.06% | 0.3042 | 18.0% | 60.5% | 91.0% |

![Model Comparison Chart](results/automatic_ml_comparison.png)

## Installation Instructions
```powershell
git clone https://github.com/Nvmohanakrishna/MiniProject.git
cd MiniProject
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
Before running live predictions, place the 6 large PrimeKG CSV files listed in [DATA/README.md](DATA/README.md) into `DATA/`.

## Execution Commands
1. **Start the Starlette 8-Step Web Dashboard** (`http://127.0.0.1:8000`):
   ```powershell
   python app.py
   ```
2. **Start the Streamlit Predictor & Auto-ML Report Dashboard** (`http://localhost:8501`):
   ```powershell
   python -m streamlit run streamlit_app.py
   ```
3. **Run the Age-Based Safety & Dosage Guidance CLI**:
   ```powershell
   python src/age_dosage_guide.py --drug Prednisone --age 35
   ```
4. **Rebuild the Top 20 Safety Dataset CSV**:
   ```powershell
   python src/build_top20_dataset.py
   ```
5. **Re-run Full Training & Reporting Pipeline**:
   ```powershell
   python train_all.py
   ```

## Conclusion
This project demonstrates an end-to-end, reproducible, and explainable drug repurposing framework combining **PrimeKG**, **R-GCN**, classical ML baselines, **counterfactual sensitivity**, **uncertainty analysis**, **novelty detection**, and **safety transparency**. While tree-based feature models achieved stronger held-out accuracy (`89.60–89.78%`) than the current 20-epoch R-GCN baseline (`80.19%`), the R-GCN provides complementary relational graph modeling and transparent evaluation across identical splits.

## Future Enhancements
- Integrate live **PubMed / Literature Evidence** validation and publication dates.
- Add **Reactome / KEGG** pathway enrichment significance testing (e.g., hypergeometric / Fisher exact tests).
- Implement gradient/mask-based **GNNExplainer** directly on the PyTorch `R-GCN` checkpoint alongside feature-perturbation counterfactuals.
- Add **Drug-to-Drug Similarity** and **Drug–Drug Interaction (DDI)** comparison using PrimeKG `drug_drug` edges.
- Replace the local demo login session with persistent backend authentication (SQLite + hashed passwords).

## References
1. Chandak, P., Huang, K., & Zitnik, M. (2023). *Building a knowledge graph to enable precision medicine*. Scientific Data, 10, 67. (PrimeKG — Harvard Dataverse)
2. Schlichtkrull, M., Kipf, T. N., Bloem, P., van den Berg, R., Titov, I., & Welling, M. (2018). *Modeling Relational Data with Graph Convolutional Networks*. ESWC.
3. Ying, R., Bourgeois, D., You, J., Zitnik, M., & Leskovec, J. (2019). *GNNExplainer: Generating Explanations for Graph Neural Networks*. NeurIPS.
4. Pedregosa, F. et al. (2011). *Scikit-learn: Machine Learning in Python*. JMLR, 12, 2825–2830.
