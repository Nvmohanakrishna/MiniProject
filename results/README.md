# Results Directory

Actual evaluation outputs generated from the real PrimeKG dataset (no fabricated metrics):

- `automatic_ml_comparison.csv` — Held-out test metrics and ranking metrics (`MRR`, `Hits@1`, `Hits@10`, `Hits@50`) for all 6 trained models
- `automatic_ml_comparison.json` — Detailed validation, test, confusion matrix, and ranking JSON report
- `automatic_ml_comparison.png` — Visual comparison chart and R-GCN validation curves
- `training_summary.json` — Full training session summary, IST timestamps, and 20-epoch R-GCN history
- `dataset_inventory.json` — Discovered PrimeKG CSV inventory
- `dataset_suitability_report.json` — Automated ML suitability classification report
