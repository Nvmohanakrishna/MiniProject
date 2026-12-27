"""PyTorch Relational Graph Convolutional Network (R-GCN) for PrimeKG link prediction."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score

from src.automatic_feature_engineering import PreparedPrimeKGData
from src.training_logger import TrainingLogger, fmt_time_24, now_ist


class RelationalGraphConv(nn.Module):
    """Sparse multi-relational graph convolution layer without external PyG dependency."""

    def __init__(self, in_dim: int, out_dim: int, num_relations: int) -> None:
        super().__init__()
        self.num_relations = num_relations
        self.self_loop = nn.Linear(in_dim, out_dim)
        self.rel_weights = nn.Parameter(torch.empty(num_relations, in_dim, out_dim))
        nn.init.xavier_uniform_(self.rel_weights)

    def forward(
        self,
        x: torch.Tensor,
        adj_by_rel: List[torch.Tensor],
    ) -> torch.Tensor:
        out = self.self_loop(x)
        for r_idx, adj in enumerate(adj_by_rel):
            if adj._nnz() == 0:
                continue
            transformed = x @ self.rel_weights[r_idx]
            out = out + torch.sparse.mm(adj, transformed)
        return out


class PrimeKGRGCN(nn.Module):
    """2-layer R-GCN encoder + bilinear/MLP link predictor for (drug, disease) pairs."""

    def __init__(
        self,
        num_nodes: int,
        num_relations: int,
        emb_dim: int = 64,
        hidden_dim: int = 64,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.node_emb = nn.Embedding(num_nodes, emb_dim)
        nn.init.xavier_uniform_(self.node_emb.weight)

        self.conv1 = RelationalGraphConv(emb_dim, hidden_dim, num_relations)
        self.conv2 = RelationalGraphConv(hidden_dim, hidden_dim, num_relations)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

        # Combines elementwise product + difference + embeddings for link scoring
        self.link_head = nn.Sequential(
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def encode(self, adj_by_rel: List[torch.Tensor]) -> torch.Tensor:
        h0 = self.node_emb.weight
        h1 = F.relu(self.norm1(self.conv1(h0, adj_by_rel)))
        h1 = self.dropout(h1)
        h2 = self.norm2(self.conv2(h1, adj_by_rel))
        return h2 + 0.5 * h1

    def score_pairs(
        self,
        node_repr: torch.Tensor,
        drug_local_idx: torch.Tensor,
        disease_local_idx: torch.Tensor,
    ) -> torch.Tensor:
        hd = node_repr[drug_local_idx]
        ht = node_repr[disease_local_idx]
        feat = torch.cat([hd, ht, hd * ht, torch.abs(hd - ht)], dim=-1)
        return self.link_head(feat).squeeze(-1)


def _build_sparse_adj(
    num_nodes: int,
    edges: List[Tuple[int, int]],
) -> torch.Tensor:
    if not edges:
        return torch.sparse_coo_tensor(
            torch.zeros((2, 0), dtype=torch.long),
            torch.zeros((0,), dtype=torch.float32),
            size=(num_nodes, num_nodes),
        ).coalesce()

    src = torch.tensor([u for u, _ in edges], dtype=torch.long)
    dst = torch.tensor([v for _, v in edges], dtype=torch.long)

    # Row-normalize by target in-degree
    deg = torch.bincount(dst, minlength=num_nodes).float().clamp(min=1.0)
    vals = 1.0 / deg[dst]
    indices = torch.stack([dst, src], dim=0)
    return torch.sparse_coo_tensor(indices, vals, size=(num_nodes, num_nodes)).coalesce()


def _build_rgcn_graph(prepared: PreparedPrimeKGData) -> Dict[str, Any]:
    """Construct compact leakage-free subgraph covering active drugs, diseases, proteins, and pathways."""
    kg = prepared.kg
    active_nodes: Set[int] = set()
    for d, dis in prepared.pairs_train + prepared.pairs_val + prepared.pairs_test:
        active_nodes.add(d)
        active_nodes.add(dis)
        prots_d = kg.drug_proteins.get(d, set())
        prots_dis = kg.disease_proteins.get(dis, set())
        active_nodes.update(prots_d)
        active_nodes.update(prots_dis)
        for p in prots_d | prots_dis:
            active_nodes.update(kg.protein_pathways.get(p, ()))

    sorted_nodes = sorted(active_nodes)
    global_to_local = {g: i for i, g in enumerate(sorted_nodes)}
    num_nodes = len(sorted_nodes)

    # Relation 0: train indication (drug -> disease)
    # Relation 1: train indication reverse (disease -> drug)
    # Relation 2: drug <-> protein
    # Relation 3: disease <-> protein
    # Relation 4: protein <-> pathway
    rel_edges: List[List[Tuple[int, int]]] = [[] for _ in range(5)]

    for d, dis in prepared.train_positive_pairs:
        ld, ldis = global_to_local[d], global_to_local[dis]
        rel_edges[0].append((ld, ldis))
        rel_edges[1].append((ldis, ld))

    for d in sorted_nodes:
        if kg.node_type.get(d) == "drug":
            ld = global_to_local[d]
            for p in kg.drug_proteins.get(d, ()):
                lp = global_to_local.get(p)
                if lp is not None:
                    rel_edges[2].append((ld, lp))
                    rel_edges[2].append((lp, ld))
        elif kg.node_type.get(d) == "disease":
            ldis = global_to_local[d]
            for p in kg.disease_proteins.get(d, ()):
                lp = global_to_local.get(p)
                if lp is not None:
                    rel_edges[3].append((ldis, lp))
                    rel_edges[3].append((lp, ldis))
        elif kg.node_type.get(d) == "gene/protein":
            lp = global_to_local[d]
            for pw in kg.protein_pathways.get(d, ()):
                lpw = global_to_local.get(pw)
                if lpw is not None:
                    rel_edges[4].append((lp, lpw))
                    rel_edges[4].append((lpw, lp))

    adj_by_rel = [_build_sparse_adj(num_nodes, edges) for edges in rel_edges]
    return {
        "num_nodes": num_nodes,
        "global_to_local": global_to_local,
        "adj_by_rel": adj_by_rel,
        "num_relations": len(adj_by_rel),
    }


def _pairs_to_tensors(
    pairs: Sequence[Tuple[int, int]],
    global_to_local: Dict[int, int],
) -> Tuple[torch.Tensor, torch.Tensor]:
    d_idx = torch.tensor([global_to_local[d] for d, _ in pairs], dtype=torch.long)
    dis_idx = torch.tensor([global_to_local[dis] for _, dis in pairs], dtype=torch.long)
    return d_idx, dis_idx


def predict_rgcn_probabilities(
    model: PrimeKGRGCN,
    adj_by_rel: List[torch.Tensor],
    global_to_local: Dict[int, int],
    pairs: Sequence[Tuple[int, int]],
) -> np.ndarray:
    """Run inference with trained R-GCN on any (drug, disease) pairs."""
    model.eval()
    with torch.no_grad():
        reprs = model.encode(adj_by_rel)
        # Handle any unseen global node gracefully with 0.5 fallback
        valid_pos = []
        valid_pairs = []
        for idx, (d, dis) in enumerate(pairs):
            if d in global_to_local and dis in global_to_local:
                valid_pos.append(idx)
                valid_pairs.append((d, dis))
        probs = np.full(len(pairs), 0.5, dtype=np.float64)
        if valid_pairs:
            d_t, dis_t = _pairs_to_tensors(valid_pairs, global_to_local)
            logits = model.score_pairs(reprs, d_t, dis_t)
            probs[valid_pos] = torch.sigmoid(logits).cpu().numpy()
        return probs


def train_rgcn_link_predictor(
    prepared: PreparedPrimeKGData,
    models_dir: Path,
    epochs: int = 20,
    lr: float = 0.005,
    seed: int = 42,
    logger: Optional[TrainingLogger] = None,
) -> Dict[str, Any]:
    """Train 2-layer R-GCN with epoch-wise IST timestamps and save checkpoint."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    total_t0 = time.perf_counter()
    if logger is not None:
        logger.log("R-GCN graph construction & training started.")

    graph_data = _build_rgcn_graph(prepared)
    num_nodes = graph_data["num_nodes"]
    global_to_local = graph_data["global_to_local"]
    adj_by_rel = graph_data["adj_by_rel"]

    train_d, train_dis = _pairs_to_tensors(prepared.pairs_train, global_to_local)
    val_d, val_dis = _pairs_to_tensors(prepared.pairs_val, global_to_local)
    test_d, test_dis = _pairs_to_tensors(prepared.pairs_test, global_to_local)

    y_train_t = torch.tensor(prepared.y_train, dtype=torch.float32)

    model = PrimeKGRGCN(
        num_nodes=num_nodes,
        num_relations=graph_data["num_relations"],
        emb_dim=48,
        hidden_dim=48,
        dropout=0.25,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.BCEWithLogitsLoss()

    best_val_auc = -1.0
    best_state = None
    epoch_history: List[Dict[str, Any]] = []

    batch_size = 2048
    n_train = len(prepared.pairs_train)

    for epoch in range(1, epochs + 1):
        ep_start_dt = now_ist()
        ep_t0 = time.perf_counter()

        model.train()
        perm = torch.randperm(n_train)
        epoch_losses = []

        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            optimizer.zero_grad()
            reprs = model.encode(adj_by_rel)
            logits = model.score_pairs(reprs, train_d[idx], train_dis[idx])
            loss = criterion(logits, y_train_t[idx])
            loss.backward()
            optimizer.step()
            epoch_losses.append(float(loss.item()))

        avg_loss = float(np.mean(epoch_losses))

        model.eval()
        with torch.no_grad():
            reprs = model.encode(adj_by_rel)
            val_probs = torch.sigmoid(model.score_pairs(reprs, val_d, val_dis)).cpu().numpy()
            val_roc = float(roc_auc_score(prepared.y_val, val_probs))
            val_pr = float(average_precision_score(prepared.y_val, val_probs))

        if val_roc > best_val_auc:
            best_val_auc = val_roc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        ep_end_dt = now_ist()
        ep_dur = round(time.perf_counter() - ep_t0, 2)

        ep_record = {
            "epoch": epoch,
            "total_epochs": epochs,
            "start_timestamp": fmt_time_24(ep_start_dt),
            "end_timestamp": fmt_time_24(ep_end_dt),
            "duration_sec": ep_dur,
            "training_loss": round(avg_loss, 5),
            "val_roc_auc": round(val_roc, 4),
            "val_pr_auc": round(val_pr, 4),
        }
        epoch_history.append(ep_record)

        if logger is not None:
            logger.timings["rgcn_epoch_durations_sec"].append(ep_dur)
            logger.raw(
                f"Epoch: {epoch}/{epochs} | "
                f"Start Timestamp: {ep_record['start_timestamp']} | "
                f"End Timestamp: {ep_record['end_timestamp']} | "
                f"Epoch Duration: {ep_dur:.2f} seconds | "
                f"Training Loss: {avg_loss:.5f} | "
                f"Validation ROC-AUC: {val_roc:.4f} | "
                f"Validation PR-AUC: {val_pr:.4f}"
            )

    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        reprs = model.encode(adj_by_rel)
        val_probs = torch.sigmoid(model.score_pairs(reprs, val_d, val_dis)).cpu().numpy()
        test_probs = torch.sigmoid(model.score_pairs(reprs, test_d, test_dis)).cpu().numpy()

    total_dur = round(time.perf_counter() - total_t0, 2)
    models_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = models_dir / "rgcn_model.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "num_nodes": num_nodes,
            "num_relations": graph_data["num_relations"],
            "emb_dim": 48,
            "hidden_dim": 48,
            "global_to_local": global_to_local,
            "adj_by_rel": adj_by_rel,
            "epoch_history": epoch_history,
        },
        ckpt_path,
    )

    if logger is not None:
        logger.timings["model_training_durations_sec"]["R-GCN"] = total_dur
        logger.log(f"R-GCN training completed. Training duration: {total_dur:.2f} seconds.")

    return {
        "model": model,
        "checkpoint_path": str(ckpt_path),
        "graph_data": graph_data,
        "val_probs": val_probs,
        "test_probs": test_probs,
        "epoch_history": epoch_history,
        "training_duration_sec": total_dur,
    }


def load_rgcn_checkpoint(ckpt_path: Path) -> Tuple[PrimeKGRGCN, Dict[int, int], List[torch.Tensor], List[dict]]:
    """Load saved R-GCN checkpoint from disk for evaluation or inference."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = PrimeKGRGCN(
        num_nodes=ckpt["num_nodes"],
        num_relations=ckpt["num_relations"],
        emb_dim=ckpt["emb_dim"],
        hidden_dim=ckpt["hidden_dim"],
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt["global_to_local"], ckpt["adj_by_rel"], ckpt["epoch_history"]
