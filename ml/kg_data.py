"""Knowledge graph data loading and subgraph lookup utilities for PrimeKG."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Set, Tuple

import pandas as pd


DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent / "DATA"


@dataclass
class KnowledgeGraphStore:
    """In-memory indexed representation of PrimeKG nodes, edges, and metadata."""

    nodes_df: pd.DataFrame
    node_name: Dict[int, str]
    node_type: Dict[int, str]
    node_source: Dict[int, str]
    drug_indices: List[int]
    disease_indices: List[int]

    # Biological adjacency sets keyed by node_index
    drug_proteins: Dict[int, Set[int]]
    disease_proteins: Dict[int, Set[int]]
    protein_drugs: Dict[int, Set[int]]
    protein_diseases: Dict[int, Set[int]]
    protein_neighbors: Dict[int, Set[int]]
    protein_pathways: Dict[int, Set[int]]
    pathway_proteins: Dict[int, Set[int]]

    # Derived 1-hop/2-hop pathway sets
    drug_pathways: Dict[int, Set[int]]
    disease_pathways: Dict[int, Set[int]]

    # Auxiliary degree / phenotype sets
    drug_effects: Dict[int, Set[int]]
    disease_phenotypes: Dict[int, Set[int]]
    drug_drug_neighbors: Dict[int, Set[int]]
    disease_disease_neighbors: Dict[int, Set[int]]

    # Ground-truth drug-disease pairs (directed as (drug_idx, disease_idx))
    indication_pairs: Set[Tuple[int, int]]
    off_label_pairs: Set[Tuple[int, int]]
    contraindication_pairs: Set[Tuple[int, int]]

    # Metadata tables indexed by node_index
    drug_meta: Dict[int, dict]
    disease_meta: Dict[int, dict]


def _build_bipartite_map(
    edges_df: pd.DataFrame,
    relation: str,
    node_type_map: Dict[int, str],
    left_type: str,
    right_type: str,
) -> Dict[int, Set[int]]:
    """Extract directed mapping left_type -> set(right_type) for a relation."""
    sub = edges_df[edges_df["relation"] == relation]
    mapping: Dict[int, Set[int]] = defaultdict(set)
    for x, y in zip(sub["x_index"].tolist(), sub["y_index"].tolist()):
        if node_type_map.get(x) == left_type and node_type_map.get(y) == right_type:
            mapping[x].add(y)
    return mapping


def _build_pair_set(
    edges_df: pd.DataFrame,
    relation: str,
    node_type_map: Dict[int, str],
    left_type: str = "drug",
    right_type: str = "disease",
) -> Set[Tuple[int, int]]:
    """Extract unique (left_type, right_type) pairs for a drug-disease relation."""
    sub = edges_df[edges_df["relation"] == relation]
    pairs: Set[Tuple[int, int]] = set()
    for x, y in zip(sub["x_index"].tolist(), sub["y_index"].tolist()):
        if node_type_map.get(x) == left_type and node_type_map.get(y) == right_type:
            pairs.add((x, y))
    return pairs


def load_knowledge_graph(data_dir: Path | str = DEFAULT_DATA_DIR) -> KnowledgeGraphStore:
    """Load PrimeKG CSVs from data_dir and build fast adjacency lookups."""
    data_path = Path(data_dir)

    nodes_df = pd.read_csv(
        data_path / "nodes.csv",
        usecols=["node_index", "node_id", "node_type", "node_name", "node_source"],
    )
    edges_df = pd.read_csv(
        data_path / "edges.csv",
        usecols=["relation", "x_index", "y_index"],
    )

    node_name = dict(zip(nodes_df["node_index"], nodes_df["node_name"].astype(str)))
    node_type = dict(zip(nodes_df["node_index"], nodes_df["node_type"].astype(str)))
    node_source = dict(zip(nodes_df["node_index"], nodes_df["node_source"].astype(str)))

    drug_indices = nodes_df.loc[nodes_df["node_type"] == "drug", "node_index"].tolist()
    disease_indices = nodes_df.loc[nodes_df["node_type"] == "disease", "node_index"].tolist()

    drug_proteins = _build_bipartite_map(edges_df, "drug_protein", node_type, "drug", "gene/protein")
    disease_proteins = _build_bipartite_map(edges_df, "disease_protein", node_type, "disease", "gene/protein")

    protein_drugs: Dict[int, Set[int]] = defaultdict(set)
    for d, prots in drug_proteins.items():
        for p in prots:
            protein_drugs[p].add(d)

    protein_diseases: Dict[int, Set[int]] = defaultdict(set)
    for dis, prots in disease_proteins.items():
        for p in prots:
            protein_diseases[p].add(dis)

    protein_neighbors = _build_bipartite_map(
        edges_df, "protein_protein", node_type, "gene/protein", "gene/protein"
    )
    protein_pathways = _build_bipartite_map(
        edges_df, "pathway_protein", node_type, "gene/protein", "pathway"
    )
    pathway_proteins = _build_bipartite_map(
        edges_df, "pathway_protein", node_type, "pathway", "gene/protein"
    )

    drug_pathways: Dict[int, Set[int]] = defaultdict(set)
    for d, prots in drug_proteins.items():
        for p in prots:
            drug_pathways[d].update(protein_pathways.get(p, ()))

    disease_pathways: Dict[int, Set[int]] = defaultdict(set)
    for dis, prots in disease_proteins.items():
        for p in prots:
            disease_pathways[dis].update(protein_pathways.get(p, ()))

    drug_effects = _build_bipartite_map(edges_df, "drug_effect", node_type, "drug", "effect/phenotype")
    disease_phenotypes = _build_bipartite_map(
        edges_df, "disease_phenotype_positive", node_type, "disease", "effect/phenotype"
    )
    drug_drug_neighbors = _build_bipartite_map(edges_df, "drug_drug", node_type, "drug", "drug")
    disease_disease_neighbors = _build_bipartite_map(
        edges_df, "disease_disease", node_type, "disease", "disease"
    )

    indication_pairs = _build_pair_set(edges_df, "indication", node_type)
    off_label_pairs = _build_pair_set(edges_df, "off-label use", node_type)
    contraindication_pairs = _build_pair_set(edges_df, "contraindication", node_type)

    drug_feat_df = pd.read_csv(
        data_path / "drug_features.csv",
        usecols=[
            "node_index",
            "description",
            "mechanism_of_action",
            "category",
            "group",
            "molecular_weight",
            "tpsa",
            "clogp",
        ],
    )
    drug_meta = drug_feat_df.set_index("node_index").to_dict(orient="index")

    disease_feat_df = pd.read_csv(
        data_path / "disease_features.csv",
        usecols=["node_index", "mondo_name", "mondo_definition", "mayo_symptoms"],
    )
    # disease_features.csv has multiple rows per node_index; keep first non-null value per column
    disease_meta = (
        disease_feat_df.groupby("node_index", sort=False).first().to_dict(orient="index")
    )

    return KnowledgeGraphStore(
        nodes_df=nodes_df,
        node_name=node_name,
        node_type=node_type,
        node_source=node_source,
        drug_indices=drug_indices,
        disease_indices=disease_indices,
        drug_proteins=drug_proteins,
        disease_proteins=disease_proteins,
        protein_drugs=protein_drugs,
        protein_diseases=protein_diseases,
        protein_neighbors=protein_neighbors,
        protein_pathways=protein_pathways,
        pathway_proteins=pathway_proteins,
        drug_pathways=drug_pathways,
        disease_pathways=disease_pathways,
        drug_effects=drug_effects,
        disease_phenotypes=disease_phenotypes,
        drug_drug_neighbors=drug_drug_neighbors,
        disease_disease_neighbors=disease_disease_neighbors,
        indication_pairs=indication_pairs,
        off_label_pairs=off_label_pairs,
        contraindication_pairs=contraindication_pairs,
        drug_meta=drug_meta,
        disease_meta=disease_meta,
    )


def extract_pair_subgraph(
    kg: KnowledgeGraphStore,
    drug_idx: int,
    disease_idx: int,
    max_proteins: int = 12,
    max_pathways: int = 6,
) -> dict:
    """Build a visualization-ready Knowledge Graph subgraph for (drug, disease)."""
    d_prots = kg.drug_proteins.get(drug_idx, set())
    dis_prots = kg.disease_proteins.get(disease_idx, set())
    shared_prots = sorted(d_prots & dis_prots)

    # Include PPI-bridged proteins if direct shared proteins are few
    ppi_bridge_edges: List[Tuple[int, int]] = []
    ppi_prots: Set[int] = set()
    for p1 in d_prots:
        for p2 in kg.protein_neighbors.get(p1, ()):
            if p2 in dis_prots and p1 != p2:
                ppi_bridge_edges.append((p1, p2))
                ppi_prots.add(p1)
                ppi_prots.add(p2)

    selected_prots = list(shared_prots[:max_proteins])
    for p in sorted(ppi_prots | d_prots | dis_prots):
        if len(selected_prots) >= max_proteins:
            break
        if p not in selected_prots:
            selected_prots.append(p)

    shared_paths = sorted(kg.drug_pathways.get(drug_idx, set()) & kg.disease_pathways.get(disease_idx, set()))
    selected_paths = shared_paths[:max_pathways]
    if len(selected_paths) < max_pathways:
        extra_paths = sorted(
            (kg.drug_pathways.get(drug_idx, set()) | kg.disease_pathways.get(disease_idx, set()))
            - set(selected_paths)
        )
        selected_paths.extend(extra_paths[: max_pathways - len(selected_paths)])

    nodes = [
        {
            "id": f"node_{drug_idx}",
            "node_index": int(drug_idx),
            "label": kg.node_name.get(drug_idx, str(drug_idx)),
            "type": "drug",
            "color": "blue",
            "source": kg.node_source.get(drug_idx, ""),
        },
        {
            "id": f"node_{disease_idx}",
            "node_index": int(disease_idx),
            "label": kg.node_name.get(disease_idx, str(disease_idx)),
            "type": "disease",
            "color": "red",
            "source": kg.node_source.get(disease_idx, ""),
        },
    ]

    for p in selected_prots:
        nodes.append(
            {
                "id": f"node_{p}",
                "node_index": int(p),
                "label": kg.node_name.get(p, str(p)),
                "type": "gene/protein",
                "color": "green",
                "source": kg.node_source.get(p, ""),
            }
        )

    for pw in selected_paths:
        nodes.append(
            {
                "id": f"node_{pw}",
                "node_index": int(pw),
                "label": kg.node_name.get(pw, str(pw)),
                "type": "pathway",
                "color": "purple",
                "source": kg.node_source.get(pw, ""),
            }
        )

    links = []
    selected_prot_set = set(selected_prots)
    selected_path_set = set(selected_paths)

    for p in selected_prots:
        if p in d_prots:
            links.append(
                {
                    "source": f"node_{drug_idx}",
                    "target": f"node_{p}",
                    "relation": "drug_protein",
                }
            )
        if p in dis_prots:
            links.append(
                {
                    "source": f"node_{p}",
                    "target": f"node_{disease_idx}",
                    "relation": "disease_protein",
                }
            )
        for pw in kg.protein_pathways.get(p, ()):
            if pw in selected_path_set:
                links.append(
                    {
                        "source": f"node_{p}",
                        "target": f"node_{pw}",
                        "relation": "pathway_protein",
                    }
                )

    seen_ppi: Set[Tuple[int, int]] = set()
    for p1, p2 in ppi_bridge_edges:
        if p1 in selected_prot_set and p2 in selected_prot_set:
            edge_key = (min(p1, p2), max(p1, p2))
            if edge_key not in seen_ppi:
                seen_ppi.add(edge_key)
                links.append(
                    {
                        "source": f"node_{p1}",
                        "target": f"node_{p2}",
                        "relation": "protein_protein",
                    }
                )
                if len(seen_ppi) >= 12:
                    break

    return {
        "nodes": nodes,
        "links": links,
        "summary": {
            "shared_proteins": [kg.node_name.get(p, str(p)) for p in shared_prots],
            "shared_pathways": [kg.node_name.get(pw, str(pw)) for pw in shared_paths],
            "ppi_bridge_count": len(ppi_bridge_edges),
        },
    }
