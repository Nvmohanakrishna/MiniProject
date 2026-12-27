"""Age-based dosage guidance module for the Top 20 PrimeKG safety dataset.

Important safety notice:
This module does NOT prescribe exact mg doses or schedules. Exact prescription
dosages depend on diagnosis, body weight/surface area, kidney/liver function,
and interacting medications, and must always be determined by a licensed doctor
or pharmacist.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
DATASET_CSV = ROOT / "DATA" / "top20_drugs_safety_dataset.csv"

# Top 5 drugs selected from strict held-out evaluation (held_out_pos >= 10)
TOP_5_HIGH_ACCURACY_DRUGS: List[str] = [
    "Prednisone",
    "Ofloxacin",
    "Betamethasone",
    "Doxorubicin",
    "Dexamethasone",
]

# General monitoring protocol flags (educational reference only)
PROTOCOL_FLAGS: Dict[str, dict] = {
    "Prednisone": {
        "requires_specialist": False,
        "weight_or_bsa_based_pediatric": True,
        "renal_check": False,
        "glucose_bp_monitoring": True,
        "taper_required_if_prolonged": True,
    },
    "Ofloxacin": {
        "requires_specialist": False,
        "weight_or_bsa_based_pediatric": True,
        "renal_check": True,
        "glucose_bp_monitoring": True,
        "taper_required_if_prolonged": False,
    },
    "Betamethasone": {
        "requires_specialist": False,
        "weight_or_bsa_based_pediatric": True,
        "renal_check": False,
        "glucose_bp_monitoring": True,
        "taper_required_if_prolonged": True,
    },
    "Doxorubicin": {
        "requires_specialist": True,
        "weight_or_bsa_based_pediatric": True,
        "renal_check": False,
        "glucose_bp_monitoring": False,
        "cardiac_monitoring": True,
    },
    "Dexamethasone": {
        "requires_specialist": False,
        "weight_or_bsa_based_pediatric": True,
        "renal_check": False,
        "glucose_bp_monitoring": True,
        "taper_required_if_prolonged": True,
    },
}


def classify_age_group(age_years: float) -> str:
    """Map numeric age in years to child / adult / senior guidance bucket."""
    if age_years < 0 or age_years > 130:
        raise ValueError(f"Age must be between 0 and 130 years, got {age_years!r}.")
    if age_years < 18:
        return "child"
    if age_years < 65:
        return "adult"
    return "senior"


def load_top20_dataset(csv_path: Path = DATASET_CSV) -> pd.DataFrame:
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {csv_path}. Run `python src/build_top20_dataset.py` first."
        )
    return pd.read_csv(csv_path).fillna("")


def get_age_dosage_guidance(
    drug_name: str,
    age_years: float,
    csv_path: Path = DATASET_CSV,
) -> dict:
    """Return structured age-based dosage guidance and safety checks for a drug."""
    age_group = classify_age_group(age_years)
    df = load_top20_dataset(csv_path)
    match = df[df["drug_name"].str.lower() == drug_name.strip().lower()]
    if match.empty:
        available = df["drug_name"].tolist()
        raise ValueError(
            f"Drug {drug_name!r} not found in {csv_path.name}. Available: {', '.join(available)}"
        )

    rec = match.iloc[0].to_dict()
    guidance_col = {
        "child": "child_dosage_guidance",
        "adult": "adult_dosage_guidance",
        "senior": "senior_dosage_guidance",
    }[age_group]

    effects = [x.strip() for x in str(rec["side_effects"]).split("|") if x.strip()]
    symptoms = [x.strip() for x in str(rec["symptoms"]).split("|") if x.strip()]
    flags = PROTOCOL_FLAGS.get(
        rec["drug_name"],
        {
            "requires_specialist": False,
            "weight_or_bsa_based_pediatric": age_group == "child",
            "renal_check": age_group == "senior",
        },
    )

    return {
        "drug_name": rec["drug_name"],
        "drug_class": rec["drug_class"],
        "age_years": age_years,
        "age_group": age_group,
        "exact_dosage_mg": "Not auto-calculated — consult a licensed doctor or pharmacist.",
        "age_based_guidance": rec[guidance_col],
        "monitoring_flags": flags,
        "food_balance_guidance": rec["food_balance_guidance"],
        "overdose_problems": rec["overdose_problems"],
        "side_effect_count": int(rec["side_effect_count"]),
        "sample_side_effects": effects[:6],
        "sample_symptoms": symptoms[:3],
        "all_5_fields_present": bool(
            effects
            and symptoms
            and rec[guidance_col]
            and rec["food_balance_guidance"]
            and rec["overdose_problems"]
        ),
        "disclaimer": (
            "Educational reference only. Never use software output to self-prescribe "
            "or change prescription medication doses."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Age-based dosage guidance & safety check for Top 20 PrimeKG drugs."
    )
    parser.add_argument(
        "--drug",
        type=str,
        default=None,
        help="Drug name (omit to display guidance for all Top 5 high-accuracy drugs).",
    )
    parser.add_argument("--age", type=float, required=True, help="Patient age in years (0-130).")
    args = parser.parse_args()

    if args.drug:
        result = get_age_dosage_guidance(args.drug, args.age)
        print(json.dumps(result, indent=2))
    else:
        results = [get_age_dosage_guidance(name, args.age) for name in TOP_5_HIGH_ACCURACY_DRUGS]
        print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
