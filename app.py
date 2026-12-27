"""Starlette web backend serving the Intelligent Drug Repurposing System."""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Optional

import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from ml.predict import DrugRepurposingPredictor


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "DATA"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
WEB_DIR = BASE_DIR / "web"


class AppState:
    predictor: Optional[DrugRepurposingPredictor] = None
    metrics: Dict[str, Any] = {}
    curves: Dict[str, Any] = {}
    top_predictions: list = []


state = AppState()


@asynccontextmanager
async def lifespan(_app: Starlette):
    state.predictor = DrugRepurposingPredictor(data_dir=DATA_DIR, artifacts_dir=ARTIFACTS_DIR)
    state.metrics = json.loads((ARTIFACTS_DIR / "metrics.json").read_text(encoding="utf-8"))
    state.curves = json.loads((ARTIFACTS_DIR / "curves.json").read_text(encoding="utf-8"))
    state.top_predictions = json.loads(
        (ARTIFACTS_DIR / "top_predictions.json").read_text(encoding="utf-8")
    )
    yield


def _require_predictor() -> DrugRepurposingPredictor:
    if state.predictor is None:
        raise RuntimeError("Model predictor is not initialized yet.")
    return state.predictor


async def index(_request: Request) -> FileResponse:
    return FileResponse(
        WEB_DIR / "index.html",
        headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"},
    )


async def health(_request: Request) -> JSONResponse:
    return JSONResponse(
        {
            "status": "ok",
            "model_loaded": state.predictor is not None,
            "best_model": state.metrics.get("best_model"),
        }
    )


async def get_overview(_request: Request) -> JSONResponse:
    auto_comp_path = BASE_DIR / "results" / "automatic_ml_comparison.json"
    auto_comparison = None
    if auto_comp_path.exists():
        try:
            auto_comparison = json.loads(auto_comp_path.read_text(encoding="utf-8"))
        except Exception:
            auto_comparison = None
    return JSONResponse(
        {
            "metrics": state.metrics,
            "curves": state.curves,
            "top_predictions": state.top_predictions,
            "auto_comparison": auto_comparison,
        }
    )


async def search_diseases(request: Request) -> JSONResponse:
    pred = _require_predictor()
    q = request.query_params.get("q", "")
    limit = min(int(request.query_params.get("limit", 12)), 30)
    return JSONResponse({"results": pred.search_diseases(q, limit=limit)})


async def get_disease(request: Request) -> JSONResponse:
    pred = _require_predictor()
    disease_idx = int(request.path_params["disease_index"])
    if disease_idx not in pred.kg.disease_meta and disease_idx not in pred.kg.node_name:
        return JSONResponse({"error": "Disease not found"}, status_code=404)
    return JSONResponse(pred.get_disease_info(disease_idx))


async def search_drugs(request: Request) -> JSONResponse:
    pred = _require_predictor()
    q = request.query_params.get("q", "")
    limit = min(int(request.query_params.get("limit", 12)), 30)
    return JSONResponse({"results": pred.search_drugs(q, limit=limit)})


async def get_drug(request: Request) -> JSONResponse:
    pred = _require_predictor()
    drug_idx = int(request.path_params["drug_index"])
    if drug_idx not in pred.kg.drug_meta and drug_idx not in pred.kg.node_name:
        return JSONResponse({"error": "Drug not found"}, status_code=404)
    return JSONResponse(pred.get_drug_info(drug_idx))


async def predict_endpoint(request: Request) -> JSONResponse:
    pred = _require_predictor()
    try:
        payload = await request.json()
    except Exception:
        return JSONResponse({"error": "Invalid JSON request body."}, status_code=400)

    disease_idx = payload.get("disease_index")
    disease_name = (payload.get("disease_name") or "").strip()
    if disease_idx is None:
        if not disease_name:
            return JSONResponse(
                {"error": "Please search and select a disease first."}, status_code=400
            )
        disease_idx = pred.resolve_disease(disease_name)
        if disease_idx is None:
            suggestions = pred.search_diseases(disease_name, limit=5)
            return JSONResponse(
                {
                    "error": f"Disease '{disease_name}' was not found in PrimeKG.",
                    "suggestions": suggestions,
                },
                status_code=404,
            )
    else:
        disease_idx = int(disease_idx)

    # Always rank top candidate drugs for the selected disease
    top_candidates = pred.rank_drugs_for_disease(disease_idx, top_k=10)

    drug_idx = payload.get("drug_index")
    drug_name = (payload.get("drug_name") or "").strip()
    if drug_idx is None:
        if drug_name:
            drug_idx = pred.resolve_drug(drug_name)
            if drug_idx is None:
                suggestions = pred.search_drugs(drug_name, limit=5)
                return JSONResponse(
                    {
                        "error": f"Drug '{drug_name}' was not found in PrimeKG.",
                        "suggestions": suggestions,
                    },
                    status_code=404,
                )
        elif top_candidates:
            drug_idx = top_candidates[0]["drug_index"]
        else:
            return JSONResponse(
                {"error": "Please select or enter an existing drug."}, status_code=400
            )
    else:
        drug_idx = int(drug_idx)

    pair_result = pred.predict_pair(drug_idx, disease_idx)
    return JSONResponse(
        {
            "disease_info": pred.get_disease_info(disease_idx),
            "drug_info": pred.get_drug_info(drug_idx),
            "prediction": pair_result,
            "top_candidates": top_candidates,
        }
    )


async def predict_drug_endpoint(request: Request) -> JSONResponse:
    pred = _require_predictor()
    try:
        payload = await request.json()
    except Exception:
        return JSONResponse({"error": "Invalid JSON request body."}, status_code=400)

    drug_idx = payload.get("drug_index")
    drug_name = (payload.get("drug_name") or "").strip()
    top_k = min(max(int(payload.get("top_k", 5)), 1), 10)

    if drug_idx is None:
        if not drug_name:
            return JSONResponse(
                {"error": "Please enter or select a drug name."}, status_code=400
            )
        drug_idx = pred.resolve_drug(drug_name)
        if drug_idx is None:
            suggestions = pred.search_drugs(drug_name, limit=6)
            return JSONResponse(
                {
                    "error": f"Drug '{drug_name}' was not found in PrimeKG. Please choose one of the suggestions below or enter an existing drug name.",
                    "suggestions": suggestions,
                },
                status_code=404,
            )
    else:
        drug_idx = int(drug_idx)

    if drug_idx not in pred.kg.drug_meta and drug_idx not in pred.kg.node_name:
        return JSONResponse({"error": "Drug not found in PrimeKG."}, status_code=404)

    top_diseases = pred.rank_diseases_for_drug(drug_idx, top_k=top_k)
    selected_disease_idx = payload.get("disease_index")
    if selected_disease_idx is None and top_diseases:
        selected_disease_idx = top_diseases[0]["disease_index"]
    elif selected_disease_idx is not None:
        selected_disease_idx = int(selected_disease_idx)

    selected_prediction = (
        pred.predict_pair(drug_idx, selected_disease_idx)
        if selected_disease_idx is not None
        else None
    )
    star_graph = pred.build_drug_star_graph(drug_idx, top_diseases, max_proteins=5)

    ist = timezone(timedelta(hours=5, minutes=30))
    generated_at = datetime.now(ist).strftime("%d %b %Y, %I:%M %p")
    target_diversity = pred.analyze_target_diversity(top_diseases)

    return JSONResponse(
        {
            "drug_info": pred.get_drug_info(drug_idx),
            "generated_at": generated_at,
            "top_diseases": top_diseases,
            "target_diversity": target_diversity,
            "selected_prediction": selected_prediction,
            "star_graph": star_graph,
            "display_name": drug_name or pred.kg.node_name.get(drug_idx, str(drug_idx)),
        }
    )


async def explain_counterfactual_endpoint(request: Request) -> JSONResponse:
    pred = _require_predictor()
    try:
        payload = await request.json()
    except Exception:
        return JSONResponse({"error": "Invalid JSON request body."}, status_code=400)

    drug_idx = payload.get("drug_index")
    disease_idx = payload.get("disease_index")
    if drug_idx is None or disease_idx is None:
        return JSONResponse({"error": "Both drug_index and disease_index are required."}, status_code=400)
    return JSONResponse(pred.explain_counterfactual(int(drug_idx), int(disease_idx)))


async def get_gnn_endpoint(_request: Request) -> JSONResponse:
    summary_path = BASE_DIR / "results" / "training_summary.json"
    comp_path = BASE_DIR / "results" / "automatic_ml_comparison.json"

    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    comp = json.loads(comp_path.read_text(encoding="utf-8")) if comp_path.exists() else {}
    rgcn = (comp.get("models") or {}).get("R-GCN", {})
    epoch_history = summary.get("rgcn_epoch_history", [])
    model_exists = (BASE_DIR / "models" / "rgcn_model.pt").exists()

    return JSONResponse(
        {
            "model_name": "R-GCN (Relational Graph Convolutional Network)",
            "checkpoint_exists": model_exists,
            "checkpoint_path": "models/rgcn_model.pt",
            "rgcn": rgcn,
            "epoch_history": epoch_history,
            "comparison_table": comp.get("comparison_table", []),
            "dataset_splits": comp.get("dataset_splits", {}),
        }
    )


async def get_drug_safety_endpoint(request: Request) -> JSONResponse:
    pred = _require_predictor()
    drug_idx = int(request.path_params["drug_index"])
    if drug_idx not in pred.kg.drug_meta and drug_idx not in pred.kg.node_name:
        return JSONResponse({"error": "Drug not found"}, status_code=404)
    age_param = request.query_params.get("age")
    age_val: Optional[float] = None
    if age_param is not None and age_param.strip() != "":
        try:
            age_val = float(age_param)
        except ValueError:
            age_val = None
    return JSONResponse(pred.get_drug_safety(drug_idx, age_years=age_val))


async def get_top20_drugs_endpoint(_request: Request) -> JSONResponse:
    pred = _require_predictor()
    rows = pred.get_top20_drug_checks()
    csv_exists = (DATA_DIR / "top20_drugs_safety_dataset.csv").exists()
    return JSONResponse(
        {
            "total": len(rows),
            "dataset_file": "DATA/top20_drugs_safety_dataset.csv",
            "csv_loaded": csv_exists,
            "note": (
                "Loaded from DATA/top20_drugs_safety_dataset.csv (PrimeKG side effects & indication symptoms + "
                "educational drug-class safety guidance with NO fabricated mg doses). TRUE means all 5 fields are "
                "present/matched; FALSE means one or more fields failed or are missing. Educational reference only — not medical advice."
            ),
            "drugs": rows,
        }
    )


async def verify_top20_drug_endpoint(request: Request) -> JSONResponse:
    pred = _require_predictor()
    try:
        payload = await request.json()
    except Exception:
        return JSONResponse({"error": "Invalid JSON request body."}, status_code=400)

    drug_name = (payload.get("drug_name") or "").strip()
    if not drug_name:
        return JSONResponse({"error": "Please select a drug from the Top 20 list."}, status_code=400)

    result = pred.verify_top20_drug_match(
        drug_name=drug_name,
        age_group=payload.get("age_group", "adult"),
        side_effect_query=payload.get("side_effect", ""),
        symptom_query=payload.get("symptom", ""),
        food_query=payload.get("food", ""),
        overdose_query=payload.get("overdose", ""),
    )
    if result is None:
        return JSONResponse(
            {"error": f"Drug '{drug_name}' is not in the Top 20 safety dataset."},
            status_code=404,
        )
    return JSONResponse(result)


routes = [
    Route("/", index, methods=["GET"]),
    Route("/api/health", health, methods=["GET"]),
    Route("/api/overview", get_overview, methods=["GET"]),
    Route("/api/gnn", get_gnn_endpoint, methods=["GET"]),
    Route("/api/top20-drugs", get_top20_drugs_endpoint, methods=["GET"]),
    Route("/api/top20-drugs/verify", verify_top20_drug_endpoint, methods=["POST"]),
    Route("/api/diseases", search_diseases, methods=["GET"]),
    Route("/api/disease/{disease_index:int}", get_disease, methods=["GET"]),
    Route("/api/drugs", search_drugs, methods=["GET"]),
    Route("/api/drug/{drug_index:int}", get_drug, methods=["GET"]),
    Route("/api/drug/{drug_index:int}/safety", get_drug_safety_endpoint, methods=["GET"]),
    Route("/api/predict", predict_endpoint, methods=["POST"]),
    Route("/api/predict-drug", predict_drug_endpoint, methods=["POST"]),
    Route("/api/explain-counterfactual", explain_counterfactual_endpoint, methods=["POST"]),
    Mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static"),
]

app = Starlette(routes=routes, lifespan=lifespan)


if __name__ == "__main__":
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=False)
