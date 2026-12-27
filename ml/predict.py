"""Inference, Knowledge Graph subgraph extraction, and Explainable AI module."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional

import joblib
import pandas as pd

from ml.features import FEATURE_NAMES, TrainIndicationIndex, _safe_float, compute_pair_features
from ml.kg_data import KnowledgeGraphStore, extract_pair_subgraph, load_knowledge_graph


DEFAULT_ARTIFACTS_DIR = Path(__file__).resolve().parent.parent / "artifacts"

DRUG_ALIASES: Dict[str, str] = {
    "aspirin": "acetylsalicylic acid",
    "acetaminophen": "paracetamol",
    "paracetamol": "acetaminophen",
    "tylenol": "acetaminophen",
    "advil": "ibuprofen",
    "motrin": "ibuprofen",
}


def _clean_text(val: object, fallback: str = "Unavailable in dataset") -> str:
    if val is None or pd.isna(val) or str(val).strip() == "":
        return fallback
    return str(val).strip()


class DrugRepurposingPredictor:
    """Loaded trained ML model + PrimeKG store for real-time predictions & XAI."""

    def __init__(
        self,
        data_dir: Path | str = Path("DATA"),
        artifacts_dir: Path | str = DEFAULT_ARTIFACTS_DIR,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.artifacts_dir = Path(artifacts_dir)
        bundle = joblib.load(self.artifacts_dir / "model.joblib")
        self.model = bundle["model"]
        self.model_name: str = bundle["model_name"]
        self.feature_names: List[str] = bundle["feature_names"]
        self.train_idx = TrainIndicationIndex.from_pairs(bundle["train_positive_pairs"])
        self.kg: KnowledgeGraphStore = load_knowledge_graph(self.data_dir)

        self.name_to_drug_idx: Dict[str, int] = {}
        for i in self.kg.drug_indices:
            key = self.kg.node_name[i].lower()
            prev = self.name_to_drug_idx.get(key)
            if prev is None or len(self.kg.drug_proteins.get(i, ())) > len(
                self.kg.drug_proteins.get(prev, ())
            ):
                self.name_to_drug_idx[key] = i

        self.name_to_disease_idx: Dict[str, int] = {}
        for i in self.kg.disease_indices:
            key = self.kg.node_name[i].lower()
            prev = self.name_to_disease_idx.get(key)
            if prev is None or len(self.kg.disease_proteins.get(i, ())) > len(
                self.kg.disease_proteins.get(prev, ())
            ):
                self.name_to_disease_idx[key] = i

    def search_diseases(self, query: str, limit: int = 12) -> List[dict]:
        q = query.strip().lower()
        matches = []
        for idx in self.kg.disease_indices:
            name = self.kg.node_name[idx]
            nl = name.lower()
            if not q or q in nl:
                prot_cnt = len(self.kg.disease_proteins.get(idx, ()))
                rank_key = (0 if nl == q else (1 if nl.startswith(q) else 2), -prot_cnt, len(name))
                matches.append(
                    (
                        rank_key,
                        {
                            "node_index": int(idx),
                            "name": name,
                            "protein_count": prot_cnt,
                        },
                    )
                )
        matches.sort(key=lambda item: item[0])
        return [item[1] for item in matches[:limit]]

    def search_drugs(self, query: str, limit: int = 12) -> List[dict]:
        q = query.strip().lower()
        q_alias = DRUG_ALIASES.get(q, q)
        matches = []
        for idx in self.kg.drug_indices:
            name = self.kg.node_name[idx]
            nl = name.lower()
            if not q or q in nl or q_alias in nl:
                prot_cnt = len(self.kg.drug_proteins.get(idx, ()))
                exact = nl in (q, q_alias)
                starts = nl.startswith(q) or nl.startswith(q_alias)
                rank_key = (0 if exact else (1 if starts else 2), -prot_cnt, len(name))
                matches.append(
                    (
                        rank_key,
                        {
                            "node_index": int(idx),
                            "name": name,
                            "protein_count": prot_cnt,
                        },
                    )
                )
        matches.sort(key=lambda item: item[0])
        return [item[1] for item in matches[:limit]]

    def get_drug_info(self, drug_idx: int) -> dict:
        meta = self.kg.drug_meta.get(drug_idx, {})
        prots = [
            self.kg.node_name.get(p, str(p))
            for p in sorted(self.kg.drug_proteins.get(drug_idx, set()))[:8]
        ]
        known_inds = sorted(
            self.kg.node_name.get(dis_idx, str(dis_idx))
            for (d_idx, dis_idx) in self.kg.indication_pairs
            if d_idx == drug_idx
        )
        mw = _safe_float(meta.get("molecular_weight"))
        tpsa = _safe_float(meta.get("tpsa"))
        clogp = _safe_float(meta.get("clogp"))
        props = []
        if not pd.isna(mw):
            props.append(f"MW: {mw:.2f}")
        if not pd.isna(tpsa):
            props.append(f"TPSA: {tpsa:.2f}")
        if not pd.isna(clogp):
            props.append(f"cLogP: {clogp:.2f}")
        category = _clean_text(meta.get("category"))
        moa = _clean_text(meta.get("mechanism_of_action"))
        if known_inds:
            known_use = ", ".join(known_inds[:3])
        elif moa != "Unavailable in dataset":
            known_use = moa[:110] + ("..." if len(moa) > 110 else "")
        else:
            known_use = category
        return {
            "node_index": int(drug_idx),
            "drug_name": self.kg.node_name.get(drug_idx, str(drug_idx)),
            "drug_category": category,
            "known_use": known_use,
            "known_indications": known_inds[:6],
            "mechanism_of_action": moa,
            "drug_description": _clean_text(meta.get("description")),
            "target_proteins": prots if prots else ["Unavailable in dataset"],
            "drug_properties": ", ".join(props) if props else "Unavailable in dataset",
        }

    def get_drug_safety(self, drug_idx: int, age_years: Optional[float] = None) -> dict:
        """Return PrimeKG side effects, contraindications, and CSV-backed age dosage guidance."""
        drug_name = self.kg.node_name.get(drug_idx, str(drug_idx))
        effects = sorted(
            self.kg.node_name.get(e_idx, str(e_idx))
            for e_idx in self.kg.drug_effects.get(drug_idx, set())
        )
        contras = sorted(
            self.kg.node_name.get(dis_idx, str(dis_idx))
            for (d_idx, dis_idx) in self.kg.contraindication_pairs
            if d_idx == drug_idx
        )

        # Pull real indication symptoms from PrimeKG
        ind_diseases = sorted(
            dis_idx
            for (d_idx, dis_idx) in self.kg.indication_pairs
            if d_idx == drug_idx
        )
        symptoms_found: List[str] = []
        seen_sym: set[str] = set()
        for dis_idx in ind_diseases:
            sym = _clean_text(self.kg.disease_meta.get(dis_idx, {}).get("mayo_symptoms"), "")
            if sym and sym.lower() not in seen_sym:
                seen_sym.add(sym.lower())
                dis_label = self.kg.node_name.get(dis_idx, str(dis_idx))
                short_sym = sym[:160] + ("..." if len(sym) > 160 else "")
                symptoms_found.append(f"{dis_label}: {short_sym}")
                if len(symptoms_found) >= 5:
                    break

        # Merge structured guidance from DATA/top20_drugs_safety_dataset.csv if available
        top20_rows = self.get_top20_drug_checks()
        matched_row = next(
            (r for r in top20_rows if r["drug_name"].lower() == drug_name.lower()),
            None,
        )

        eff_age = 35.0 if age_years is None else float(age_years)
        if eff_age < 0 or eff_age > 130:
            eff_age = 35.0
        age_group = "child" if eff_age < 18 else ("adult" if eff_age < 65 else "senior")

        if matched_row is not None:
            from src.age_dosage_guide import PROTOCOL_FLAGS

            guidance_map = {
                "child": matched_row.get("child_dosage_guidance", ""),
                "adult": matched_row.get("adult_dosage_guidance", ""),
                "senior": matched_row.get("senior_dosage_guidance", ""),
            }
            flags = PROTOCOL_FLAGS.get(
                matched_row["drug_name"],
                {
                    "requires_specialist": False,
                    "weight_or_bsa_based_pediatric": age_group == "child",
                    "renal_check": age_group == "senior",
                },
            )
            checks = {
                "side_effects": len(effects) > 0,
                "symptoms": len(matched_row.get("symptoms", symptoms_found)) > 0,
                "age_quantity": bool(guidance_map[age_group]),
                "food_balance": bool(matched_row.get("food_balance_info")),
                "overdose_problems": bool(matched_row.get("overdose_info")),
            }
            matched_count = sum(1 for v in checks.values() if v)
            return {
                "node_index": int(drug_idx),
                "drug_name": drug_name,
                "drug_class": matched_row.get("drug_class", "Unavailable in dataset"),
                "in_top20_dataset": True,
                "age_years": eff_age,
                "age_group": age_group,
                "age_based_guidance": guidance_map[age_group],
                "child_dosage_guidance": guidance_map["child"],
                "adult_dosage_guidance": guidance_map["adult"],
                "senior_dosage_guidance": guidance_map["senior"],
                "monitoring_flags": flags,
                "food_balance_guidance": matched_row.get("food_balance_info", ""),
                "overdose_problems": matched_row.get("overdose_info", ""),
                "symptoms": matched_row.get("symptoms", symptoms_found),
                "side_effect_count": len(effects),
                "side_effects": effects[:30],
                "contraindication_count": len(contras),
                "contraindications": contras[:24],
                "dosage_status": "Structured Guidance Available (No Fabricated mg)",
                "dosage_notice": (
                    "Exact mg doses depend on diagnosis, body weight/surface area, and organ function — "
                    "always confirm the final prescription dose with a licensed doctor or pharmacist."
                ),
                "checks": checks,
                "matched_count": matched_count,
                "total_fields": 5,
                "all_matched": matched_count == 5,
                "status_label": "TRUE" if matched_count == 5 else "FALSE",
                "data_source": matched_row.get("data_source", "PrimeKG + Safety Dataset CSV"),
            }

        checks = {
            "side_effects": len(effects) > 0,
            "symptoms": len(symptoms_found) > 0,
            "age_quantity": False,
            "food_balance": False,
            "overdose_problems": False,
        }
        matched_count = sum(1 for v in checks.values() if v)
        return {
            "node_index": int(drug_idx),
            "drug_name": drug_name,
            "drug_class": _clean_text(self.kg.drug_meta.get(drug_idx, {}).get("category")),
            "in_top20_dataset": False,
            "age_years": eff_age,
            "age_group": age_group,
            "age_based_guidance": "Not in the Top 20 safety dataset — consult a licensed doctor or pharmacist for age-specific dosing.",
            "monitoring_flags": {},
            "food_balance_guidance": "Unavailable in dataset — follow physician/pharmacist dietary instructions.",
            "overdose_problems": "Unavailable in dataset — seek emergency medical care immediately if overdose is suspected.",
            "symptoms": symptoms_found,
            "side_effect_count": len(effects),
            "side_effects": effects[:30],
            "contraindication_count": len(contras),
            "contraindications": contras[:24],
            "dosage_status": "Not in Top 20 Safety Dataset",
            "dosage_notice": (
                "This drug is not in DATA/top20_drugs_safety_dataset.csv. PrimeKG provides side effects and "
                "contraindications; consult a licensed doctor or pharmacist for age-based dosage, diet, and overdose safety."
            ),
            "checks": checks,
            "matched_count": matched_count,
            "total_fields": 5,
            "all_matched": False,
            "status_label": "FALSE",
            "data_source": "PrimeKG only",
        }

    def get_drug_completeness_check(self, drug_idx: int) -> dict:
        """Evaluate the 5 requested safety fields honestly against PrimeKG."""
        effects = sorted(
            self.kg.node_name.get(e_idx, str(e_idx))
            for e_idx in self.kg.drug_effects.get(drug_idx, set())
        )
        ind_diseases = sorted(
            dis_idx
            for (d_idx, dis_idx) in self.kg.indication_pairs
            if d_idx == drug_idx
        )
        symptoms_found: List[str] = []
        seen_sym: set[str] = set()
        for dis_idx in ind_diseases:
            sym = _clean_text(self.kg.disease_meta.get(dis_idx, {}).get("mayo_symptoms"), "")
            if sym and sym.lower() not in seen_sym:
                seen_sym.add(sym.lower())
                dis_label = self.kg.node_name.get(dis_idx, str(dis_idx))
                short_sym = sym[:180] + ("..." if len(sym) > 180 else "")
                symptoms_found.append(f"{dis_label}: {short_sym}")
                if len(symptoms_found) >= 5:
                    break

        checks = {
            "side_effects": len(effects) > 0,
            "symptoms": len(symptoms_found) > 0,
            "age_quantity": False,
            "food_balance": False,
            "overdose_problems": False,
        }
        matched_count = sum(1 for v in checks.values() if v)
        all_matched = matched_count == 5

        return {
            "node_index": int(drug_idx),
            "drug_name": self.kg.node_name.get(drug_idx, str(drug_idx)),
            "indication_count": len(ind_diseases),
            "side_effect_count": len(effects),
            "protein_count": len(self.kg.drug_proteins.get(drug_idx, set())),
            "side_effects": effects[:20],
            "symptoms": symptoms_found,
            "age_quantity_info": "Unavailable in PrimeKG dataset — consult a doctor/pharmacist.",
            "food_balance_info": "Unavailable in PrimeKG dataset — follow physician dietary guidance.",
            "overdose_info": "Unavailable in PrimeKG dataset — seek emergency medical care if overdose is suspected.",
            "checks": checks,
            "matched_count": matched_count,
            "total_fields": 5,
            "all_matched": all_matched,
            "status_label": "TRUE" if all_matched else "FALSE",
        }

    def get_top20_drug_checks(self) -> List[dict]:
        """Load the top 20 drugs safety dataset CSV and compute 5-field TRUE/FALSE status."""
        csv_path = self.data_dir / "top20_drugs_safety_dataset.csv"
        if csv_path.exists():
            df = pd.read_csv(csv_path).fillna("")
            rows: List[dict] = []
            for rec in df.to_dict(orient="records"):
                effects = [x.strip() for x in str(rec.get("side_effects", "")).split("|") if x.strip()]
                symptoms = [x.strip() for x in str(rec.get("symptoms", "")).split("|") if x.strip()]
                child_d = str(rec.get("child_dosage_guidance", "")).strip()
                adult_d = str(rec.get("adult_dosage_guidance", "")).strip()
                senior_d = str(rec.get("senior_dosage_guidance", "")).strip()
                food = str(rec.get("food_balance_guidance", "")).strip()
                overdose = str(rec.get("overdose_problems", "")).strip()

                checks = {
                    "side_effects": len(effects) > 0,
                    "symptoms": len(symptoms) > 0,
                    "age_quantity": bool(child_d and adult_d and senior_d),
                    "food_balance": bool(food),
                    "overdose_problems": bool(overdose),
                }
                matched_count = sum(1 for v in checks.values() if v)
                all_matched = matched_count == 5

                rows.append(
                    {
                        "rank": int(rec.get("rank", len(rows) + 1)),
                        "node_index": int(rec.get("node_index", 0)),
                        "drug_name": str(rec.get("drug_name", "")),
                        "drug_class": str(rec.get("drug_class", "")),
                        "indication_count": int(rec.get("indication_count", 0)),
                        "side_effect_count": int(rec.get("side_effect_count", len(effects))),
                        "protein_count": int(rec.get("protein_count", 0)),
                        "side_effects": effects,
                        "symptoms": symptoms,
                        "child_dosage_guidance": child_d,
                        "adult_dosage_guidance": adult_d,
                        "senior_dosage_guidance": senior_d,
                        "age_quantity_info": f"Child: {child_d} | Adult: {adult_d} | Senior: {senior_d}",
                        "food_balance_info": food,
                        "overdose_info": overdose,
                        "data_source": str(rec.get("data_source", "")),
                        "checks": checks,
                        "matched_count": matched_count,
                        "total_fields": 5,
                        "all_matched": all_matched,
                        "status_label": "TRUE" if all_matched else "FALSE",
                    }
                )
            return rows

        ind_counts: Dict[int, int] = {}
        for d_idx, _dis_idx in self.kg.indication_pairs:
            ind_counts[d_idx] = ind_counts.get(d_idx, 0) + 1

        candidates = []
        for d_idx in self.kg.drug_indices:
            ic = ind_counts.get(d_idx, 0)
            ec = len(self.kg.drug_effects.get(d_idx, ()))
            pc = len(self.kg.drug_proteins.get(d_idx, ()))
            if ic >= 1 and ec >= 1 and pc >= 1:
                score = ic * 3 + ec + pc * 2
                candidates.append((score, d_idx))

        candidates.sort(key=lambda item: item[0], reverse=True)
        rows = []
        for rank, (_score, d_idx) in enumerate(candidates[:20], start=1):
            item = self.get_drug_completeness_check(d_idx)
            item["rank"] = rank
            rows.append(item)
        return rows

    def verify_top20_drug_match(
        self,
        drug_name: str,
        age_group: str = "adult",
        side_effect_query: str = "",
        symptom_query: str = "",
        food_query: str = "",
        overdose_query: str = "",
    ) -> Optional[dict]:
        """Verify user-entered attributes against DATA/top20_drugs_safety_dataset.csv."""
        rows = self.get_top20_drug_checks()
        target = drug_name.strip().lower()
        row = next((r for r in rows if r["drug_name"].lower() == target), None)
        if row is None:
            return None

        age_key = age_group.strip().lower()
        age_text = (
            row.get("child_dosage_guidance", "")
            if age_key == "child"
            else row.get("senior_dosage_guidance", "")
            if age_key == "senior"
            else row.get("adult_dosage_guidance", "")
        )

        def _matches_text(query: str, haystack: str) -> bool:
            q = query.strip().lower()
            if not q:
                return bool(haystack.strip())
            return q in haystack.lower()

        checks = {
            "side_effects": _matches_text(side_effect_query, " | ".join(row["side_effects"])),
            "symptoms": _matches_text(symptom_query, " | ".join(row["symptoms"])),
            "age_quantity": bool(age_text.strip()),
            "food_balance": _matches_text(food_query, row["food_balance_info"]),
            "overdose_problems": _matches_text(overdose_query, row["overdose_info"]),
        }
        matched_count = sum(1 for v in checks.values() if v)
        all_matched = matched_count == 5

        return {
            "drug_name": row["drug_name"],
            "drug_class": row.get("drug_class", ""),
            "age_group": age_key,
            "age_guidance": age_text,
            "checks": checks,
            "matched_count": matched_count,
            "total_fields": 5,
            "all_matched": all_matched,
            "status_label": "TRUE" if all_matched else "FALSE",
            "food_balance_info": row["food_balance_info"],
            "overdose_info": row["overdose_info"],
        }

    def get_disease_info(self, disease_idx: int) -> dict:
        meta = self.kg.disease_meta.get(disease_idx, {})
        prots = [
            self.kg.node_name.get(p, str(p))
            for p in sorted(self.kg.disease_proteins.get(disease_idx, set()))[:10]
        ]
        pathways = [
            self.kg.node_name.get(pw, str(pw))
            for pw in sorted(self.kg.disease_pathways.get(disease_idx, set()))[:6]
        ]
        return {
            "node_index": int(disease_idx),
            "disease_name": self.kg.node_name.get(disease_idx, str(disease_idx)),
            "definition": _clean_text(meta.get("mondo_definition")),
            "symptoms": _clean_text(meta.get("mayo_symptoms")),
            "associated_proteins": prots if prots else ["Unavailable in dataset"],
            "protein_count": len(self.kg.disease_proteins.get(disease_idx, set())),
            "associated_pathways": pathways if pathways else ["Unavailable in dataset"],
        }

    def predict_pair(self, drug_idx: int, disease_idx: int) -> dict:
        feats = compute_pair_features(self.kg, self.train_idx, drug_idx, disease_idx)
        row_df = pd.DataFrame([feats], columns=self.feature_names)
        prob = float(self.model.predict_proba(row_df)[0, 1])

        d_prots = self.kg.drug_proteins.get(drug_idx, set())
        dis_prots = self.kg.disease_proteins.get(disease_idx, set())
        shared_prots = [self.kg.node_name[p] for p in sorted(d_prots & dis_prots)]

        d_paths = self.kg.drug_pathways.get(drug_idx, set())
        dis_paths = self.kg.disease_pathways.get(disease_idx, set())
        shared_paths = [self.kg.node_name[pw] for pw in sorted(d_paths & dis_paths)]

        ppi_2hop = int(feats["ppi_2hop_paths"])
        if prob >= 0.80 and (shared_prots or shared_paths):
            evidence_level = "High"
        elif prob >= 0.65 or ppi_2hop >= 3:
            evidence_level = "Medium"
        else:
            evidence_level = "Low / Exploratory"

        known_status = "Novel Candidate"
        if (drug_idx, disease_idx) in self.kg.indication_pairs:
            known_status = "Known Indication in PrimeKG"
        elif (drug_idx, disease_idx) in self.kg.off_label_pairs:
            known_status = "Known Off-Label Use in PrimeKG"
        elif (drug_idx, disease_idx) in self.kg.contraindication_pairs:
            known_status = "Contraindicated in PrimeKG"

        reasons = []
        if shared_prots:
            reasons.append(
                f"Direct target overlap: shares {len(shared_prots)} protein(s) "
                f"({', '.join(shared_prots[:5])})."
            )
        else:
            reasons.append("No direct shared target protein recorded in PrimeKG between this drug and disease.")
        if ppi_2hop > 0:
            reasons.append(
                f"Protein-protein interaction (PPI) network connects drug targets to disease proteins via {ppi_2hop} 2-hop path(s)."
            )
        if shared_paths:
            reasons.append(
                f"Shared biological pathway involvement: {', '.join(shared_paths[:4])}."
            )
        if feats["max_drug_sim_via_protein"] > 0:
            reasons.append(
                f"Target-profile similarity of {feats['max_drug_sim_via_protein']:.2f} with other drugs known to treat this disease."
            )
        reasons.append(f"Knowledge Graph status: {known_status}.")

        target_display = shared_prots[:5] if shared_prots else [
            self.kg.node_name[p] for p in sorted(d_prots)[:5]
        ]
        pathway_display = shared_paths[:3] if shared_paths else [
            self.kg.node_name[pw] for pw in sorted(d_paths)[:3]
        ]

        return {
            "disease_index": int(disease_idx),
            "disease_name": self.kg.node_name.get(disease_idx, str(disease_idx)),
            "drug_index": int(drug_idx),
            "drug_name": self.kg.node_name.get(drug_idx, str(drug_idx)),
            "predicted_association": "Associated (Repurposing Candidate)" if prob >= 0.5 else "Unlikely Association",
            "probability_score": round(prob, 4),
            "probability_percent": round(prob * 100.0, 2),
            "evidence_level": evidence_level,
            "known_kg_status": known_status,
            "target_proteins": target_display if target_display else ["Unavailable in dataset"],
            "therapeutic_pathways": pathway_display if pathway_display else ["Unavailable in dataset"],
            "explanation": {
                "reasons": reasons,
                "shared_proteins": shared_prots,
                "shared_pathways": shared_paths,
                "ppi_2hop_paths": ppi_2hop,
                "model_used": self.model_name,
            },
            "knowledge_graph": extract_pair_subgraph(self.kg, drug_idx, disease_idx),
            "disclaimer": "Research prediction only — not a medical diagnosis or treatment recommendation.",
        }

    def rank_drugs_for_disease(self, disease_idx: int, top_k: int = 10, candidate_limit: int = 400) -> List[dict]:
        """Score candidate drugs that share proteins/pathways with the disease."""
        dis_prots = self.kg.disease_proteins.get(disease_idx, set())
        cand_drugs = set()
        for p in dis_prots:
            cand_drugs.update(self.kg.protein_drugs.get(p, ()))
            for nbr in self.kg.protein_neighbors.get(p, ()):
                cand_drugs.update(self.kg.protein_drugs.get(nbr, ()))
                if len(cand_drugs) >= candidate_limit:
                    break
            if len(cand_drugs) >= candidate_limit:
                break

        if not cand_drugs:
            cand_drugs = set(self.kg.drug_indices[:candidate_limit])

        cand_list = sorted(cand_drugs)[:candidate_limit]
        feat_rows = [
            compute_pair_features(self.kg, self.train_idx, d_idx, disease_idx)
            for d_idx in cand_list
        ]
        df = pd.DataFrame(feat_rows, columns=self.feature_names)
        probs = self.model.predict_proba(df)[:, 1]

        ranked = sorted(zip(cand_list, probs.tolist()), key=lambda item: item[1], reverse=True)
        results = []
        for rank, (d_idx, prob) in enumerate(ranked[:top_k], start=1):
            d_prots = self.kg.drug_proteins.get(d_idx, set())
            shared_prots = [self.kg.node_name[p] for p in sorted(d_prots & dis_prots)]
            shared_paths = [
                self.kg.node_name[pw]
                for pw in sorted(
                    self.kg.drug_pathways.get(d_idx, set())
                    & self.kg.disease_pathways.get(disease_idx, set())
                )
            ]
            results.append(
                {
                    "rank": rank,
                    "drug_index": int(d_idx),
                    "drug_name": self.kg.node_name.get(d_idx, str(d_idx)),
                    "disease_index": int(disease_idx),
                    "disease_name": self.kg.node_name.get(disease_idx, str(disease_idx)),
                    "probability_score": round(float(prob), 4),
                    "target_proteins": (shared_prots or [self.kg.node_name[p] for p in sorted(d_prots)])[:4],
                    "biological_pathways": (
                        shared_paths or [self.kg.node_name[pw] for pw in sorted(self.kg.drug_pathways.get(d_idx, set()))]
                    )[:2],
                }
            )
        return results

    def rank_diseases_for_drug(
        self, drug_idx: int, top_k: int = 5, candidate_limit: int = 400
    ) -> List[dict]:
        """Score candidate diseases sharing proteins, PPI paths, or indications with the drug."""
        d_prots = self.kg.drug_proteins.get(drug_idx, set())
        cand_diseases = set()

        # Include directly protein-linked diseases first
        for p in d_prots:
            cand_diseases.update(self.kg.protein_diseases.get(p, ()))
            if len(cand_diseases) >= candidate_limit:
                break

        # Expand via 1-hop PPI neighbors if needed
        if len(cand_diseases) < candidate_limit:
            for p in d_prots:
                for nbr in self.kg.protein_neighbors.get(p, ()):
                    cand_diseases.update(self.kg.protein_diseases.get(nbr, ()))
                    if len(cand_diseases) >= candidate_limit:
                        break
                if len(cand_diseases) >= candidate_limit:
                    break

        # Also include known indications for context so drug's strongest known/novel diseases rank properly
        for d_i, dis_i in self.kg.indication_pairs:
            if d_i == drug_idx:
                cand_diseases.add(dis_i)

        if not cand_diseases:
            cand_diseases = set(self.kg.disease_indices[:candidate_limit])

        cand_list = sorted(cand_diseases)[:candidate_limit]
        feat_rows = [
            compute_pair_features(self.kg, self.train_idx, drug_idx, dis_idx)
            for dis_idx in cand_list
        ]
        df = pd.DataFrame(feat_rows, columns=self.feature_names)
        probs = self.model.predict_proba(df)[:, 1]

        # Prioritize strong probability while slightly favoring diverse disease names
        ranked = sorted(
            zip(cand_list, probs.tolist(), feat_rows),
            key=lambda item: item[1],
            reverse=True,
        )
        d_paths = self.kg.drug_pathways.get(drug_idx, set())
        results: List[dict] = []
        seen_names: set[str] = set()
        for dis_idx, prob, feats in ranked:
            dis_name = self.kg.node_name.get(dis_idx, str(dis_idx))
            key_name = dis_name.lower().replace(" (disease)", "").strip()
            if key_name in seen_names:
                continue
            seen_names.add(key_name)

            dis_meta = self.kg.disease_meta.get(dis_idx, {})
            dis_desc = _clean_text(dis_meta.get("mondo_definition"))
            if len(dis_desc) > 220:
                dis_desc = dis_desc[:217].rsplit(" ", 1)[0] + "..."

            dis_prots = self.kg.disease_proteins.get(dis_idx, set())
            shared_prots = [self.kg.node_name[p] for p in sorted(d_prots & dis_prots)]
            shared_paths = [
                self.kg.node_name[pw]
                for pw in sorted(d_paths & self.kg.disease_pathways.get(dis_idx, set()))
            ]
            ppi_2hop = int(feats["ppi_2hop_paths"])
            drug_sim = float(feats.get("max_drug_sim_via_protein", 0.0))

            if prob >= 0.78 and (shared_prots or shared_paths):
                evidence_level = "High"
            elif prob >= 0.60 or ppi_2hop >= 3:
                evidence_level = "Medium"
            else:
                evidence_level = "Low"

            if (drug_idx, dis_idx) in self.kg.indication_pairs:
                known_status = "Known Indication"
            elif (drug_idx, dis_idx) in self.kg.off_label_pairs:
                known_status = "Off-Label Use"
            elif (drug_idx, dis_idx) in self.kg.contraindication_pairs:
                known_status = "Contraindicated"
            else:
                known_status = "Novel Candidate"

            reasons = []
            if shared_prots:
                reasons.append(
                    f"Shares {len(shared_prots)} direct target protein(s) in PrimeKG ({', '.join(shared_prots[:5])})."
                )
            else:
                reasons.append(
                    "No direct shared target protein recorded in PrimeKG; prediction draws on broader network connectivity."
                )
            if ppi_2hop > 0:
                reasons.append(
                    f"Protein-protein interaction (PPI) network connects drug targets to disease genes via {ppi_2hop} 2-hop path(s)."
                )
            if shared_paths:
                reasons.append(
                    f"Converges on shared biological pathway(s): {', '.join(shared_paths[:3])}."
                )
            if drug_sim > 0:
                reasons.append(
                    f"Target-profile similarity of {drug_sim:.2f} with other drugs indicated for this disease."
                )
            reasons.append(
                f"{self.model_name} confidence: {prob * 100.0:.2f}% ({evidence_level} evidence) • KG status: {known_status}."
            )

            target_list = (
                shared_prots or [self.kg.node_name[p] for p in sorted(d_prots)]
            )[:4]
            pathway_list = (
                shared_paths or [self.kg.node_name[pw] for pw in sorted(d_paths)]
            )[:3]

            results.append(
                {
                    "rank": len(results) + 1,
                    "disease_index": int(dis_idx),
                    "disease_name": dis_name,
                    "disease_description": dis_desc,
                    "drug_index": int(drug_idx),
                    "drug_name": self.kg.node_name.get(drug_idx, str(drug_idx)),
                    "probability_score": round(float(prob), 4),
                    "probability_percent": round(float(prob) * 100.0, 2),
                    "evidence_level": evidence_level,
                    "known_kg_status": known_status,
                    "target_proteins": target_list if target_list else ["Unavailable in dataset"],
                    "shared_proteins": shared_prots[:8],
                    "shared_pathways": shared_paths[:5],
                    "pathway": pathway_list[0] if pathway_list else "Unavailable in dataset",
                    "biological_pathways": pathway_list,
                    "ppi_2hop_paths": ppi_2hop,
                    "drug_sim_score": round(drug_sim, 3),
                    "model_used": self.model_name,
                    "explanation_reasons": reasons,
                    **self._compute_uncertainty_novelty_priority(
                        feats=feats,
                        prob=float(prob),
                        known_status=known_status,
                        shared_prot_count=len(shared_prots),
                        shared_path_count=len(shared_paths),
                        ppi_2hop=ppi_2hop,
                    ),
                }
            )
            if len(results) >= top_k:
                break
        return results

    def _compute_uncertainty_novelty_priority(
        self,
        feats: dict,
        prob: float,
        known_status: str,
        shared_prot_count: int,
        shared_path_count: int,
        ppi_2hop: int,
    ) -> dict:
        """Compute ensemble uncertainty, novelty category, and research priority score."""
        # Ensemble uncertainty across RandomForest trees (if supported)
        tree_std = 0.0
        agreement_pct = 100.0 if prob >= 0.5 else 100.0
        if hasattr(self.model, "estimators_") and self.model.estimators_:
            import numpy as np

            x_vec = np.array([[feats.get(c, 0.0) for c in self.feature_names]], dtype=float)
            tree_probs = np.array([float(est.predict_proba(x_vec)[0, 1]) for est in self.model.estimators_])
            tree_std = float(np.std(tree_probs))
            pred_pos = prob >= 0.5
            agreement_pct = float(np.mean((tree_probs >= 0.5) == pred_pos) * 100.0)

        if tree_std < 0.08:
            uncertainty_level = "Low Uncertainty"
        elif tree_std < 0.16:
            uncertainty_level = "Moderate Uncertainty"
        else:
            uncertainty_level = "High Uncertainty"

        if known_status == "Known Indication":
            novelty_label = "Known Association"
            novelty_tag = "Documented"
            novelty_bonus = 2.0
        elif known_status == "Off-Label Use":
            novelty_label = "Previously Reported"
            novelty_tag = "Off-Label"
            novelty_bonus = 6.0
        elif known_status == "Contraindicated":
            novelty_label = "Contraindicated"
            novelty_tag = "Caution"
            novelty_bonus = 0.0
        else:
            novelty_label = "New Model Candidate"
            novelty_tag = "Needs Validation"
            novelty_bonus = 10.0

        # Evidence support (max 25 pts) + Probability (45 pts) + Certainty (20 pts) + Novelty (10 pts)
        ev_raw = min(shared_prot_count * 5 + shared_path_count * 4 + min(ppi_2hop, 10), 25)
        certainty_pts = max(0.0, 1.0 - min(tree_std / 0.3, 1.0)) * 20.0
        priority_score = round(prob * 45.0 + ev_raw + certainty_pts + novelty_bonus, 1)

        return {
            "uncertainty_std": round(tree_std, 4),
            "uncertainty_level": uncertainty_level,
            "model_agreement_pct": round(agreement_pct, 1),
            "novelty_label": novelty_label,
            "novelty_tag": novelty_tag,
            "research_priority_score": min(100.0, priority_score),
            "supporting_evidence_count": int(shared_prot_count + shared_path_count + min(ppi_2hop, 20)),
        }

    def analyze_target_diversity(self, top_diseases: List[dict]) -> dict:
        """Detect hub-protein over-reliance across a drug's predicted diseases (PDF Sec 4A)."""
        from collections import Counter

        counts: Counter = Counter()
        total = max(len(top_diseases), 1)
        for d in top_diseases:
            seen_for_row = set(d.get("target_proteins") or [])
            for p in seen_for_row:
                if p and p != "Unavailable in dataset":
                    counts[p] += 1

        if not counts:
            return {
                "unique_protein_count": 0,
                "most_frequent_protein": None,
                "most_frequent_count": 0,
                "dominance_percent": 0.0,
                "over_reliance_warning": False,
                "summary": "No target protein links found in PrimeKG for these predictions.",
            }

        top_prot, top_cnt = counts.most_common(1)[0]
        dom_pct = round((top_cnt / total) * 100.0, 1)
        warn = len(top_diseases) >= 3 and dom_pct >= 60.0
        return {
            "unique_protein_count": len(counts),
            "most_frequent_protein": top_prot,
            "most_frequent_count": int(top_cnt),
            "dominance_percent": dom_pct,
            "over_reliance_warning": warn,
            "top_proteins": [{"protein": p, "count": int(c)} for p, c in counts.most_common(5)],
            "summary": (
                f"Hub-protein alert: '{top_prot}' appears in {top_cnt}/{len(top_diseases)} predictions ({dom_pct}%). "
                "Verify independent pathway/literature evidence."
                if warn
                else f"Healthy target diversity: {len(counts)} unique target proteins across {len(top_diseases)} predictions."
            ),
        }

    def explain_counterfactual(self, drug_idx: int, disease_idx: int) -> dict:
        """Real feature-perturbation counterfactual sensitivity using the trained model."""
        base_feats = compute_pair_features(self.kg, self.train_idx, drug_idx, disease_idx)
        base_df = pd.DataFrame([base_feats], columns=self.feature_names)
        base_prob = float(self.model.predict_proba(base_df)[0, 1])

        groups = [
            ("Direct Target Protein Overlap", ["shared_protein_count", "shared_protein_jaccard"]),
            ("2-Hop PPI Network Bridges", ["ppi_2hop_paths"]),
            ("Shared Biological Pathways", ["shared_pathway_count", "shared_pathway_jaccard"]),
            ("Drug Target-Profile Similarity", ["max_drug_sim_via_protein", "mean_drug_sim_via_protein", "max_drug_sim_via_pathway"]),
            ("Disease Network Similarity", ["max_disease_sim_via_protein", "mean_disease_sim_via_protein", "max_disease_sim_via_pathway"]),
        ]

        perturbations = []
        for label, cols in groups:
            was_active = any(float(base_feats.get(c, 0.0)) > 0 for c in cols)
            mod = dict(base_feats)
            for c in cols:
                mod[c] = 0.0
            new_prob = float(self.model.predict_proba(pd.DataFrame([mod], columns=self.feature_names))[0, 1])
            delta_pct = round((new_prob - base_prob) * 100.0, 2)
            flips = (base_prob >= 0.5) != (new_prob >= 0.5)
            perturbations.append(
                {
                    "factor": label,
                    "was_active": was_active,
                    "base_percent": round(base_prob * 100.0, 2),
                    "perturbed_percent": round(new_prob * 100.0, 2),
                    "delta_percent": delta_pct,
                    "impact_magnitude": round(abs(delta_pct), 2),
                    "flips_prediction": flips,
                }
            )

        perturbations.sort(key=lambda x: x["impact_magnitude"], reverse=True)
        top_factor = perturbations[0] if perturbations else None

        pair_detail = self.predict_pair(drug_idx, disease_idx)
        return {
            "drug_name": self.kg.node_name.get(drug_idx, str(drug_idx)),
            "disease_name": self.kg.node_name.get(disease_idx, str(disease_idx)),
            "base_probability_percent": round(base_prob * 100.0, 2),
            "top_influential_factor": top_factor["factor"] if top_factor else None,
            "perturbations": perturbations,
            "explanation": pair_detail["explanation"],
            "shared_proteins": pair_detail["explanation"]["shared_proteins"],
            "shared_pathways": pair_detail["explanation"]["shared_pathways"],
            "known_kg_status": pair_detail["known_kg_status"],
            "evidence_level": pair_detail["evidence_level"],
            "summary": (
                f"Removing '{top_factor['factor']}' shifts the predicted probability by "
                f"{top_factor['delta_percent']:+.2f}% "
                f"({top_factor['base_percent']:.2f}% → {top_factor['perturbed_percent']:.2f}%)"
                + (" — flipping the prediction!" if top_factor["flips_prediction"] else ".")
                if top_factor and top_factor["impact_magnitude"] > 0
                else "Prediction is robust to removing each single feature group individually."
            ),
        }

    def build_drug_star_graph(
        self, drug_idx: int, top_diseases: List[dict], max_proteins: int = 5
    ) -> dict:
        """Build a radial star Knowledge Graph around the selected drug."""
        drug_name = self.kg.node_name.get(drug_idx, str(drug_idx))
        d_prots = self.kg.drug_proteins.get(drug_idx, set())

        # Pick proteins shared with the top predicted diseases first
        prot_scores: Dict[int, int] = {}
        disease_ids = [d["disease_index"] for d in top_diseases]
        for dis_idx in disease_ids:
            dis_prots = self.kg.disease_proteins.get(dis_idx, set())
            for p in d_prots & dis_prots:
                prot_scores[p] = prot_scores.get(p, 0) + 2
        for p in sorted(d_prots):
            if p not in prot_scores:
                prot_scores[p] = 1

        chosen_prots = [
            p for p, _ in sorted(prot_scores.items(), key=lambda kv: (-kv[1], kv[0]))[:max_proteins]
        ]

        nodes = [
            {
                "id": f"drug_{drug_idx}",
                "node_index": int(drug_idx),
                "label": drug_name,
                "type": "drug",
                "color": "blue",
            }
        ]
        links = []

        for d in top_diseases:
            dis_idx = d["disease_index"]
            nodes.append(
                {
                    "id": f"disease_{dis_idx}",
                    "node_index": int(dis_idx),
                    "label": d["disease_name"],
                    "type": "disease",
                    "color": "red",
                    "probability_score": d["probability_score"],
                    "evidence_level": d["evidence_level"],
                }
            )
            links.append(
                {
                    "source": f"drug_{drug_idx}",
                    "target": f"disease_{dis_idx}",
                    "relation": "predicted_association",
                }
            )

        for p in chosen_prots:
            nodes.append(
                {
                    "id": f"protein_{p}",
                    "node_index": int(p),
                    "label": self.kg.node_name.get(p, str(p)),
                    "type": "protein",
                    "color": "green",
                }
            )
            links.append(
                {
                    "source": f"drug_{drug_idx}",
                    "target": f"protein_{p}",
                    "relation": "drug_protein",
                }
            )
            for dis_idx in disease_ids:
                if p in self.kg.disease_proteins.get(dis_idx, set()):
                    links.append(
                        {
                            "source": f"protein_{p}",
                            "target": f"disease_{dis_idx}",
                            "relation": "disease_protein",
                        }
                    )

        return {"nodes": nodes, "links": links}

    def resolve_drug(self, name: str) -> Optional[int]:
        key = name.strip().lower()
        key = DRUG_ALIASES.get(key, key)
        return self.name_to_drug_idx.get(key)

    def resolve_disease(self, name: str) -> Optional[int]:
        return self.name_to_disease_idx.get(name.strip().lower())


def main() -> None:
    parser = argparse.ArgumentParser(description="Run drug-disease prediction using trained model.")
    parser.add_argument("--drug", type=str, required=True, help="Drug name (e.g. Aspirin)")
    parser.add_argument("--disease", type=str, required=True, help="Disease name (e.g. hypertension)")
    parser.add_argument("--data-dir", type=Path, default=Path("DATA"))
    parser.add_argument("--artifacts-dir", type=Path, default=DEFAULT_ARTIFACTS_DIR)
    args = parser.parse_args()

    predictor = DrugRepurposingPredictor(data_dir=args.data_dir, artifacts_dir=args.artifacts_dir)
    d_idx = predictor.resolve_drug(args.drug)
    dis_idx = predictor.resolve_disease(args.disease)
    if d_idx is None:
        raise SystemExit(f"Drug not found: {args.drug!r}. Try searching via search_drugs().")
    if dis_idx is None:
        raise SystemExit(f"Disease not found: {args.disease!r}. Try searching via search_diseases().")

    result = predictor.predict_pair(d_idx, dis_idx)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
