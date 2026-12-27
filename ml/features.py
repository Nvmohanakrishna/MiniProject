"""Leakage-free feature engineering for drug-disease link prediction."""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence, Set, Tuple

import numpy as np
import pandas as pd

from ml.kg_data import KnowledgeGraphStore

_NUM_RE = re.compile(r"(-?\d+(?:\.\d+)?)\s*\.?\s*$")


FEATURE_NAMES: List[str] = [
    "shared_protein_count",
    "shared_protein_jaccard",
    "ppi_2hop_paths",
    "shared_pathway_count",
    "shared_pathway_jaccard",
    "drug_protein_degree",
    "disease_protein_degree",
    "drug_pathway_degree",
    "disease_pathway_degree",
    "drug_effect_degree",
    "disease_phenotype_degree",
    "drug_drug_degree",
    "disease_disease_degree",
    "train_drug_indication_degree",
    "train_disease_indication_degree",
    "max_drug_sim_via_protein",
    "mean_drug_sim_via_protein",
    "max_drug_sim_via_pathway",
    "max_disease_sim_via_protein",
    "mean_disease_sim_via_protein",
    "max_disease_sim_via_pathway",
    "molecular_weight",
    "tpsa",
    "clogp",
    "has_chem_props",
]


@dataclass
class TrainIndicationIndex:
    """Lookup of known indications strictly from the training split."""

    drug_to_diseases: Dict[int, Set[int]]
    disease_to_drugs: Dict[int, Set[int]]

    @classmethod
    def from_pairs(cls, positive_train_pairs: Iterable[Tuple[int, int]]) -> "TrainIndicationIndex":
        drug_to_diseases: Dict[int, Set[int]] = defaultdict(set)
        disease_to_drugs: Dict[int, Set[int]] = defaultdict(set)
        for d, dis in positive_train_pairs:
            drug_to_diseases[d].add(dis)
            disease_to_drugs[dis].add(d)
        return cls(drug_to_diseases=drug_to_diseases, disease_to_drugs=disease_to_drugs)


def _jaccard(a: Set[int], b: Set[int]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if inter == 0:
        return 0.0
    return inter / float(len(a | b))


def _safe_float(val: object) -> float:
    if val is None or pd.isna(val):
        return float("nan")
    if isinstance(val, (int, float)):
        return float(val)
    text = str(val).strip()
    if not text:
        return float("nan")
    try:
        return float(text)
    except ValueError:
        match = _NUM_RE.search(text)
        if match:
            return float(match.group(1))
        return float("nan")


def compute_pair_features(
    kg: KnowledgeGraphStore,
    train_idx: TrainIndicationIndex,
    drug_idx: int,
    disease_idx: int,
) -> Dict[str, float]:
    """Compute interpretable biological + KG features for one (drug, disease) pair."""
    d_prots = kg.drug_proteins.get(drug_idx, set())
    dis_prots = kg.disease_proteins.get(disease_idx, set())
    shared_prots = d_prots & dis_prots

    # 2-hop PPI paths: drug -> p1 -- p2 <- disease (excluding direct shared self-loops)
    ppi_2hop = 0
    if d_prots and dis_prots:
        for p1 in d_prots:
            nbrs = kg.protein_neighbors.get(p1)
            if nbrs:
                ppi_2hop += len(nbrs & dis_prots)

    d_paths = kg.drug_pathways.get(drug_idx, set())
    dis_paths = kg.disease_pathways.get(disease_idx, set())
    shared_paths = d_paths & dis_paths

    # Leave-one-out on train indication index to prevent target leakage
    other_diseases = train_idx.drug_to_diseases.get(drug_idx, set()) - {disease_idx}
    other_drugs = train_idx.disease_to_drugs.get(disease_idx, set()) - {drug_idx}

    drug_prot_sims = [
        _jaccard(d_prots, kg.drug_proteins.get(od, set())) for od in other_drugs
    ]
    drug_path_sims = [
        _jaccard(d_paths, kg.drug_pathways.get(od, set())) for od in other_drugs
    ]
    dis_prot_sims = [
        _jaccard(dis_prots, kg.disease_proteins.get(odis, set())) for odis in other_diseases
    ]
    dis_path_sims = [
        _jaccard(dis_paths, kg.disease_pathways.get(odis, set())) for odis in other_diseases
    ]

    d_meta = kg.drug_meta.get(drug_idx, {})
    mw = _safe_float(d_meta.get("molecular_weight"))
    tpsa = _safe_float(d_meta.get("tpsa"))
    clogp = _safe_float(d_meta.get("clogp"))
    has_chem = 0.0 if (np.isnan(mw) and np.isnan(tpsa) and np.isnan(clogp)) else 1.0

    return {
        "shared_protein_count": float(len(shared_prots)),
        "shared_protein_jaccard": _jaccard(d_prots, dis_prots),
        "ppi_2hop_paths": float(ppi_2hop),
        "shared_pathway_count": float(len(shared_paths)),
        "shared_pathway_jaccard": _jaccard(d_paths, dis_paths),
        "drug_protein_degree": float(len(d_prots)),
        "disease_protein_degree": float(len(dis_prots)),
        "drug_pathway_degree": float(len(d_paths)),
        "disease_pathway_degree": float(len(dis_paths)),
        "drug_effect_degree": float(len(kg.drug_effects.get(drug_idx, set()))),
        "disease_phenotype_degree": float(len(kg.disease_phenotypes.get(disease_idx, set()))),
        "drug_drug_degree": float(len(kg.drug_drug_neighbors.get(drug_idx, set()))),
        "disease_disease_degree": float(len(kg.disease_disease_neighbors.get(disease_idx, set()))),
        "train_drug_indication_degree": float(len(other_diseases)),
        "train_disease_indication_degree": float(len(other_drugs)),
        "max_drug_sim_via_protein": max(drug_prot_sims) if drug_prot_sims else 0.0,
        "mean_drug_sim_via_protein": float(np.mean(drug_prot_sims)) if drug_prot_sims else 0.0,
        "max_drug_sim_via_pathway": max(drug_path_sims) if drug_path_sims else 0.0,
        "max_disease_sim_via_protein": max(dis_prot_sims) if dis_prot_sims else 0.0,
        "mean_disease_sim_via_protein": float(np.mean(dis_prot_sims)) if dis_prot_sims else 0.0,
        "max_disease_sim_via_pathway": max(dis_path_sims) if dis_path_sims else 0.0,
        "molecular_weight": mw,
        "tpsa": tpsa,
        "clogp": clogp,
        "has_chem_props": has_chem,
    }


def build_feature_matrix(
    kg: KnowledgeGraphStore,
    train_idx: TrainIndicationIndex,
    pairs: Sequence[Tuple[int, int]],
) -> pd.DataFrame:
    """Build a DataFrame of features for a sequence of (drug_idx, disease_idx) pairs."""
    rows = [compute_pair_features(kg, train_idx, d, dis) for d, dis in pairs]
    return pd.DataFrame(rows, columns=FEATURE_NAMES)
