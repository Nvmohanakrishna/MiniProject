"""Streamlit Dashboard for Intelligent Drug Repurposing & Automatic ML Training Reports."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from ml.predict import DrugRepurposingPredictor


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "DATA"
ARTIFACTS_DIR = ROOT / "artifacts"
RESULTS_DIR = ROOT / "results"
LOGS_DIR = ROOT / "logs"

st.set_page_config(
    page_title="Intelligent Drug Repurposing System",
    page_icon="💊",
    layout="wide",
)


@st.cache_resource(show_spinner="Loading PrimeKG Knowledge Graph & trained ML predictor...")
def load_predictor() -> DrugRepurposingPredictor:
    return DrugRepurposingPredictor(data_dir=DATA_DIR, artifacts_dir=ARTIFACTS_DIR)


def load_json_if_exists(path: Path) -> dict | list | None:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def main() -> None:
    st.title("Intelligent Drug Repurposing System")
    st.caption(
        "Discovering New Therapeutic Uses for Existing Drugs Using Artificial Intelligence, "
        "Knowledge Graphs, and Machine Learning. *(Research predictions only — not medical advice.)*"
    )

    tab_predict, tab_auto_ml = st.tabs(
        ["Drug Repurposing Predictor", "Automatic ML Discovery & Training Report"]
    )

    # -------------------------------------------------------------------------
    # TAB 1: Interactive Drug Repurposing Predictor
    # -------------------------------------------------------------------------
    with tab_predict:
        predictor = load_predictor()

        col_left, col_right = st.columns([1, 1])
        with col_left:
            st.subheader("1. Search & Select Disease")
            dis_query = st.text_input("Search disease", value="type 2 diabetes mellitus")
            dis_matches = predictor.search_diseases(dis_query, limit=15)
            selected_disease_idx = None
            if dis_matches:
                dis_labels = [f"{m['name']} ({m['protein_count']} proteins)" for m in dis_matches]
                chosen_dis_label = st.selectbox("Matching diseases in PrimeKG", dis_labels)
                selected_disease_idx = dis_matches[dis_labels.index(chosen_dis_label)]["node_index"]
                dis_info = predictor.get_disease_info(selected_disease_idx)
                st.info(
                    f"**Selected Disease:** {dis_info['disease_name']}  \n"
                    f"**Definition:** {dis_info['definition'][:260]}  \n"
                    f"**Proteins:** {', '.join(dis_info['associated_proteins'][:6])}"
                )
            else:
                st.warning("No matching diseases found in PrimeKG.")

        with col_right:
            st.subheader("2. Drug Information & Prediction")
            drug_query = st.text_input("Search or enter drug name", value="Metformin")
            drug_matches = predictor.search_drugs(drug_query, limit=15)
            selected_drug_idx = None
            if drug_matches:
                drug_labels = [f"{m['name']} ({m['protein_count']} targets)" for m in drug_matches]
                chosen_drug_label = st.selectbox("Matching drugs in PrimeKG", drug_labels)
                selected_drug_idx = drug_matches[drug_labels.index(chosen_drug_label)]["node_index"]
                d_info = predictor.get_drug_info(selected_drug_idx)
                st.text_input("Drug Category", value=d_info["drug_category"], disabled=True)
                st.text_input("Target Protein(s)", value=", ".join(d_info["target_proteins"]), disabled=True)
                st.text_input("Drug Properties", value=d_info["drug_properties"], disabled=True)
                st.text_area("Drug Description", value=d_info["drug_description"], height=90, disabled=True)
            else:
                st.warning("No matching drug found in PrimeKG.")

        if st.button("Predict Possible Drugs", type="primary", use_container_width=True):
            if selected_disease_idx is not None and selected_drug_idx is not None:
                res = predictor.predict_pair(selected_drug_idx, selected_disease_idx)
                st.subheader("3. Drug & Disease Prediction Results")
                res_df = pd.DataFrame(
                    [
                        {"Attribute": "Selected Disease Name", "Value": res["disease_name"]},
                        {"Attribute": "Selected Drug Name", "Value": res["drug_name"]},
                        {"Attribute": "Predicted Drug-Disease Association", "Value": res["predicted_association"]},
                        {"Attribute": "Prediction Probability Score", "Value": f"{res['probability_percent']:.2f}%"},
                        {"Attribute": "Evidence Level", "Value": res["evidence_level"]},
                        {"Attribute": "PrimeKG Status", "Value": res["known_kg_status"]},
                        {"Attribute": "Target Proteins", "Value": ", ".join(res["target_proteins"])},
                        {"Attribute": "Possible Therapeutic Pathway", "Value": "; ".join(res["therapeutic_pathways"])},
                    ]
                )
                st.table(res_df)

                st.subheader("Explainable AI Reasoning")
                for i, reason in enumerate(res["explanation"]["reasons"], start=1):
                    st.write(f"{i}. {reason}")

                st.subheader("Top Candidate Drugs for Selected Disease")
                top_cands = predictor.rank_drugs_for_disease(selected_disease_idx, top_k=10)
                st.dataframe(pd.DataFrame(top_cands), use_container_width=True)

    # -------------------------------------------------------------------------
    # TAB 2: Automatic ML Discovery, Training & Timestamped Performance Report
    # -------------------------------------------------------------------------
    with tab_auto_ml:
        summary = load_json_if_exists(RESULTS_DIR / "training_summary.json")
        inventory = load_json_if_exists(RESULTS_DIR / "dataset_inventory.json")
        suitability = load_json_if_exists(RESULTS_DIR / "dataset_suitability_report.json")
        comparison = load_json_if_exists(RESULTS_DIR / "automatic_ml_comparison.json")
        log_path = LOGS_DIR / "training_history.log"

        if not summary or not comparison:
            st.warning(
                "No automatic training summary found yet. Run `python train_all.py` to generate reports."
            )
            return

        st.subheader("Training Session Overview & Timestamps (IST)")
        timings = summary.get("timings", {})
        s_info = summary.get("summary", {})
        best_m = s_info.get("best_model_metrics", {})

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Best Model", s_info.get("best_model_name", "N/A"))
        c2.metric("Best Test Accuracy", f"{best_m.get('accuracy', 0.0) * 100:.2f}%")
        c3.metric("Best ROC-AUC", f"{best_m.get('roc_auc', 0.0) * 100:.2f}%")
        c4.metric("Best PR-AUC", f"{best_m.get('pr_auc', 0.0) * 100:.2f}%")

        c5, c6, c7, c8 = st.columns(4)
        c5.metric("CSVs Discovered", s_info.get("total_datasets_discovered", 0))
        c6.metric("Models Trained", s_info.get("total_models_trained", 0))
        c7.metric("Total Duration", f"{timings.get('total_session_duration_sec', 0.0):.2f}s")
        c8.metric("Dataset Size (GB)", f"{summary.get('total_size_gb_decimal', 0.0):.3f} GB")

        st.write(
            f"**Training Start:** `{timings.get('session_start_timestamp', 'N/A')}`  |  "
            f"**Training End:** `{timings.get('session_end_timestamp', 'N/A')}`  |  "
            f"**Dataset Root:** `{summary.get('dataset_root', 'N/A')}`"
        )

        # Downloads
        st.subheader("Downloadable Reports")
        dl1, dl2, dl3 = st.columns(3)
        with dl1:
            st.download_button(
                "Download training_summary.json",
                data=(RESULTS_DIR / "training_summary.json").read_bytes(),
                file_name="training_summary.json",
                mime="application/json",
            )
        with dl2:
            comp_csv_path = RESULTS_DIR / "automatic_ml_comparison.csv"
            if comp_csv_path.exists():
                st.download_button(
                    "Download automatic_ml_comparison.csv",
                    data=comp_csv_path.read_bytes(),
                    file_name="automatic_ml_comparison.csv",
                    mime="text/csv",
                )
        with dl3:
            if log_path.exists():
                st.download_button(
                    "Download training_history.log",
                    data=log_path.read_bytes(),
                    file_name="training_history.log",
                    mime="text/plain",
                )

        # Discovered CSV Datasets & Suitability + Processing Durations
        st.subheader("Discovered CSV Datasets, Suitability & Processing Durations")
        if inventory and suitability:
            insp_durs = timings.get("dataset_inspection_durations_sec", {})
            prep_durs = timings.get("dataset_preprocessing_durations_sec", {})
            ds_rows = []
            for d in suitability.get("datasets", []):
                fname = d["filename"]
                ds_rows.append(
                    {
                        "Filename": fname,
                        "Relative Path": d["relative_path"],
                        "Size (MB)": d["size_mb"],
                        "Rows": d["rows"],
                        "Columns": d["columns"],
                        "Suitability Category": d["suitability_category"],
                        "Inspect (s)": insp_durs.get(fname, 0.0),
                        "Preprocess (s)": prep_durs.get(fname, 0.0),
                        "Duplicates": d["duplicate_rows"],
                        "Missing Cells": d["missing_values_total"],
                    }
                )
            st.dataframe(pd.DataFrame(ds_rows), use_container_width=True)

        # Model Comparison (Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC, MRR, Hits@K)
        st.subheader("Model Performance & Ranking Comparison")
        comp_df = pd.DataFrame(comparison.get("comparison_table", []))
        st.dataframe(comp_df, use_container_width=True)

        comp_png = RESULTS_DIR / "automatic_ml_comparison.png"
        if comp_png.exists():
            st.image(str(comp_png), caption="Held-Out Test Comparison & R-GCN Validation Curves")

        # R-GCN Epoch-Wise Training Progress
        epoch_hist = summary.get("rgcn_epoch_history", [])
        if epoch_hist:
            st.subheader("R-GCN Epoch-Wise Training Progress")
            ep_df = pd.DataFrame(epoch_hist)
            st.dataframe(ep_df, use_container_width=True)

            fig, ax = plt.subplots(figsize=(9, 3.6))
            ax.plot(ep_df["epoch"], ep_df["training_loss"], marker="o", label="Training Loss", color="#dc2626")
            ax.plot(ep_df["epoch"], ep_df["val_roc_auc"], marker="s", label="Validation ROC-AUC", color="#2563eb")
            ax.plot(ep_df["epoch"], ep_df["val_pr_auc"], marker="^", label="Validation PR-AUC", color="#16a34a")
            ax.set_xlabel("Epoch")
            ax.set_title("R-GCN Loss & Validation AUC per Epoch")
            ax.grid(True, linestyle="--", alpha=0.35)
            ax.legend()
            st.pyplot(fig)
            plt.close(fig)

        # Training Logs
        st.subheader("Timestamped Training Logs (logs/training_history.log)")
        if log_path.exists():
            log_text = log_path.read_text(encoding="utf-8")
            st.text_area("Execution Log", value=log_text[-12000:], height=320)


if __name__ == "__main__":
    main()
