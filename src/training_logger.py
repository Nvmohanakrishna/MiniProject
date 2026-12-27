"""Asia/Kolkata (IST) timestamped terminal and file logging + duration tracking."""

from __future__ import annotations

import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    from zoneinfo import ZoneInfo

    IST_TZ = ZoneInfo("Asia/Kolkata")
except Exception:
    IST_TZ = timezone(timedelta(hours=5, minutes=30), name="IST")


def now_ist() -> datetime:
    """Return current datetime in Asia/Kolkata (IST)."""
    return datetime.now(IST_TZ)


def fmt_time_24(dt: Optional[datetime] = None) -> str:
    dt = dt or now_ist()
    return dt.strftime("%H:%M:%S IST")


def fmt_time_12(dt: Optional[datetime] = None) -> str:
    dt = dt or now_ist()
    return dt.strftime("%I:%M:%S %p IST")


def fmt_date(dt: Optional[datetime] = None) -> str:
    dt = dt or now_ist()
    return dt.strftime("%d-%m-%Y")


def fmt_full(dt: Optional[datetime] = None) -> str:
    dt = dt or now_ist()
    return dt.strftime("%d-%m-%Y %I:%M:%S %p IST")


class TrainingLogger:
    """Writes structured IST-timestamped logs to terminal and logs/training_history.log."""

    def __init__(self, log_path: Path | str = Path("logs/training_history.log")) -> None:
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.session_start_dt = now_ist()
        self.session_t0 = time.perf_counter()
        self.timings: Dict[str, Any] = {
            "session_start_timestamp": fmt_full(self.session_start_dt),
            "session_end_timestamp": None,
            "total_session_duration_sec": 0.0,
            "discovery_duration_sec": 0.0,
            "dataset_inspection_durations_sec": {},
            "dataset_preprocessing_durations_sec": {},
            "feature_engineering_duration_sec": 0.0,
            "model_training_durations_sec": {},
            "rgcn_epoch_durations_sec": [],
            "evaluation_duration_sec": 0.0,
            "total_pipeline_duration_sec": 0.0,
        }
        self.lines: List[str] = []
        # Append a clear run separator so historical logs remain preserved
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write("\n")

    def raw(self, message: str = "") -> None:
        print(message, flush=True)
        self.lines.append(message)
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(message + "\n")

    def log(self, message: str, dt: Optional[datetime] = None) -> None:
        ts = fmt_time_24(dt)
        line = f"[{ts}] {message}"
        self.raw(line)

    def log_session_start(
        self,
        project_title: str,
        dataset_root: str,
        total_csv_files: int,
        total_size_gb: float,
    ) -> None:
        bar = "=" * 52
        self.raw(bar)
        self.raw("AUTOMATIC MACHINE LEARNING TRAINING STARTED")
        self.raw(bar)
        self.raw(f"Project: {project_title}")
        self.raw(f"Start Date: {fmt_date(self.session_start_dt)}")
        self.raw(f"Start Time: {fmt_time_12(self.session_start_dt)}")
        self.raw(f"Dataset Root: {dataset_root}")
        self.raw(f"Total CSV Files Found: {total_csv_files}")
        self.raw(f"Total Dataset Size: {total_size_gb:.3f} GB")
        self.raw(bar)

    def log_final_report(self, summary: Dict[str, Any]) -> None:
        end_dt = now_ist()
        total_dur = round(time.perf_counter() - self.session_t0, 2)
        self.timings["session_end_timestamp"] = fmt_full(end_dt)
        self.timings["total_session_duration_sec"] = total_dur
        self.timings["total_pipeline_duration_sec"] = total_dur

        best = summary.get("best_model_metrics", {})
        bar = "=" * 52
        self.raw(bar)
        self.raw("FINAL MACHINE LEARNING TRAINING REPORT")
        self.raw(bar)
        self.raw(f"Total Datasets Discovered: {summary.get('total_datasets_discovered', 0)}")
        self.raw(f"Total Datasets Processed: {summary.get('total_datasets_processed', 0)}")
        self.raw(f"Total Datasets Suitable for ML: {summary.get('total_datasets_suitable_ml', 0)}")
        self.raw(
            f"Total Datasets Used for Graph Construction: {summary.get('total_datasets_graph', 0)}"
        )
        self.raw(f"Total Models Trained: {summary.get('total_models_trained', 0)}")
        self.raw(f"Total Training Duration: {total_dur:.2f} seconds")
        self.raw(f"Best Performing Model: {summary.get('best_model_name', 'N/A')}")
        self.raw(
            f"Best Test Accuracy: {best.get('accuracy', 0.0) * 100:.2f}%"
            if "accuracy" in best
            else "Best Test Accuracy: N/A"
        )
        self.raw(f"Precision: {best.get('precision', 0.0):.4f}")
        self.raw(f"Recall: {best.get('recall', 0.0):.4f}")
        self.raw(f"F1-Score: {best.get('f1_score', 0.0):.4f}")
        self.raw(f"ROC-AUC: {best.get('roc_auc', 0.0):.4f}")
        self.raw(f"PR-AUC: {best.get('pr_auc', 0.0):.4f}")
        self.raw(f"Training Start Timestamp: {self.timings['session_start_timestamp']}")
        self.raw(f"Training End Timestamp: {self.timings['session_end_timestamp']}")
        self.raw(bar)
        self.raw("TRAINING COMPLETED SUCCESSFULLY")
        self.raw(bar)
