"""Generate DATA/top20_drugs_safety_dataset.csv combining real PrimeKG records
(side effects & indication symptoms) with general, non-prescriptive educational
safety guidance (age-based dosing status, food/diet balance, overdose risks).

Note: Exact mg doses are intentionally NOT fabricated. Prescription dosing must
always be determined by a licensed physician or pharmacist.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict

import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "DATA"
OUT_CSV = DATA_DIR / "top20_drugs_safety_dataset.csv"

# High-level educational safety reference per drug class / drug (no invented mg doses).
CLINICAL_REFERENCE: Dict[str, dict] = {
    "Dexamethasone": {
        "drug_class": "Systemic Corticosteroid",
        "child_guidance": "Prescription-only pediatric dosing individualized by weight/indication; long-term use requires growth monitoring.",
        "adult_guidance": "Prescription-only dosing individualized by condition and duration; taper gradually when stopping.",
        "senior_guidance": "Monitor closely for blood pressure, blood glucose, bone density, and infection risk; lowest effective dose.",
        "food_balance": "Take oral tablets with food or milk to reduce stomach irritation. Favor a balanced diet lower in excess sodium/sugar and rich in calcium, vitamin D, and potassium unless restricted.",
        "overdose_problems": "Acute toxicity is uncommon, but excessive or prolonged intake can cause severe high blood pressure, high blood sugar, fluid retention, GI bleeding, mood changes, and adrenal suppression. Seek medical evaluation immediately.",
    },
    "Hydrocortisone": {
        "drug_class": "Corticosteroid",
        "child_guidance": "Weight- and indication-based pediatric dosing prescribed by a clinician; monitor growth on chronic therapy.",
        "adult_guidance": "Dose depends on replacement vs anti-inflammatory indication and route (oral/IV/topical); follow prescription.",
        "senior_guidance": "Higher risk of fluid retention, hypertension, osteoporosis, and glucose spikes; monitor regularly.",
        "food_balance": "Take oral hydrocortisone with food/milk to lessen stomach upset. Maintain balanced electrolytes (potassium/calcium) and avoid excessive sodium and alcohol.",
        "overdose_problems": "Excess dose may lead to swelling, high blood pressure, elevated blood sugar, hypokalemia, stomach ulceration, and adrenal axis suppression. Contact poison control or emergency care.",
    },
    "Doxorubicin": {
        "drug_class": "Anthracycline Chemotherapy (IV Only)",
        "child_guidance": "Specialist pediatric oncology dosing only (body surface area based); strict cardiac monitoring required.",
        "adult_guidance": "Hospital IV infusion dosed by oncology team using body surface area and cumulative lifetime cardiac limits.",
        "senior_guidance": "Increased sensitivity to cardiotoxicity and bone marrow suppression; specialist dose adjustment needed.",
        "food_balance": "Stay well hydrated and eat small, nutrient-dense, protein-rich cooked meals to manage nausea and maintain strength; practice food safety if blood counts are low.",
        "overdose_problems": "Medical emergency: severe bone marrow suppression (low WBC/platelets), dangerous heart toxicity (arrhythmias/heart failure), severe mucositis, and life-threatening infection risk.",
    },
    "Prednisolone": {
        "drug_class": "Systemic Corticosteroid",
        "child_guidance": "Pediatric dose calculated by clinician based on body weight and condition; monitor growth during prolonged therapy.",
        "adult_guidance": "Individualized prescription dose; do not stop abruptly after prolonged use without medical tapering.",
        "senior_guidance": "Monitor blood pressure, blood glucose, bone health, and vision/cataracts; use lowest effective duration.",
        "food_balance": "Take with food or milk to protect the stomach. Limit high-salt/high-sugar foods and support bone health with adequate calcium, vitamin D, and lean protein.",
        "overdose_problems": "High or prolonged excess exposure can cause fluid retention, severe hyperglycemia, hypertension, electrolyte imbalance, GI bleeding, confusion, and adrenal suppression. Seek medical care.",
    },
    "Betamethasone": {
        "drug_class": "Corticosteroid",
        "child_guidance": "Specialist-directed dosing only; avoid excessive topical/systemic exposure due to adrenal and growth risks.",
        "adult_guidance": "Dose varies strictly by formulation (topical, injection, oral) and medical condition; follow physician instructions.",
        "senior_guidance": "Higher risk of skin thinning (topical), elevated blood pressure, blood sugar rise, and bone loss.",
        "food_balance": "For oral corticosteroid courses, take with meals and maintain a balanced low-sodium, calcium- and potassium-rich diet; stay hydrated and limit alcohol.",
        "overdose_problems": "Excess systemic exposure can cause severe swelling, high blood pressure, high blood sugar, potassium loss, mood disturbances, and adrenal suppression. Seek urgent medical advice.",
    },
    "Triamcinolone": {
        "drug_class": "Corticosteroid",
        "child_guidance": "Prescription-only dosing adjusted by route (nasal/topical/injection) and age; monitor growth if long-term.",
        "adult_guidance": "Follow exact formulation-specific directions from a clinician; do not exceed prescribed frequency.",
        "senior_guidance": "Watch for bruising/skin thinning, elevated blood pressure, blood glucose changes, and bone loss.",
        "food_balance": "For systemic therapy, maintain a balanced diet rich in calcium/vitamin D, moderate sodium and added sugars, and avoid excess alcohol that increases GI irritation.",
        "overdose_problems": "Excessive use may trigger fluid retention, hyperglycemia, hypertension, hypokalemia, GI irritation, and hypothalamic-pituitary-adrenal suppression. Seek medical attention.",
    },
    "Methylprednisolone": {
        "drug_class": "Systemic Corticosteroid",
        "child_guidance": "Weight- and indication-based pediatric dosing determined by a physician; regular growth monitoring if chronic.",
        "adult_guidance": "Often prescribed as individualized oral taper or IV therapy; follow exact schedule provided by clinician.",
        "senior_guidance": "Monitor glucose, blood pressure, electrolytes, and fracture/infection risk carefully.",
        "food_balance": "Take oral doses with food or milk to reduce stomach upset. Prefer low-sodium, balanced meals rich in calcium, vitamin D, and potassium; avoid heavy alcohol use.",
        "overdose_problems": "Excess intake risks fluid retention, high blood pressure, dangerously elevated glucose, potassium depletion, GI ulceration/bleeding, mood changes, and adrenal suppression.",
    },
    "Prednisone": {
        "drug_class": "Systemic Corticosteroid",
        "child_guidance": "Pediatric dose individualized by weight and diagnosis; monitor growth and vaccination timing with pediatrician.",
        "adult_guidance": "Prescription-only individualized dose (often taken in the morning); taper only as directed by physician.",
        "senior_guidance": "Higher risk of osteoporosis, hypertension, hyperglycemia, cataracts, and infections; close monitoring needed.",
        "food_balance": "Take with food or milk. Choose balanced meals lower in excess salt/sugar with adequate protein, calcium, vitamin D, and potassium; avoid excess alcohol.",
        "overdose_problems": "Overuse/overdose can lead to severe high blood sugar, fluid overload, high blood pressure, hypokalemia, GI bleeding, psychiatric symptoms, and adrenal suppression. Contact medical care.",
    },
    "Aripiprazole": {
        "drug_class": "Atypical Antipsychotic",
        "child_guidance": "Approved only for specific pediatric diagnoses under specialist psychiatry supervision; monitor weight and mood.",
        "adult_guidance": "Prescription-only individualized dosing with gradual titration by clinician based on response and tolerability.",
        "senior_guidance": "Use extreme caution in older adults (especially dementia-related psychosis warnings); monitor falls and blood pressure.",
        "food_balance": "May be taken with or without food. Maintain a balanced diet to manage potential weight/blood sugar changes, stay hydrated, and avoid alcohol.",
        "overdose_problems": "Symptoms may include extreme drowsiness, vomiting, tremor, agitation, rapid/irregular heartbeat, fainting, and severe movement symptoms. Seek emergency medical care immediately.",
    },
    "Paroxetine": {
        "drug_class": "SSRI Antidepressant",
        "child_guidance": "Generally avoided in children/adolescents except specialist-directed cases; boxed warning for suicidal thoughts monitoring.",
        "adult_guidance": "Individualized prescription dose, usually once daily; never stop abruptly due to withdrawal symptoms.",
        "senior_guidance": "Often requires lower physician-adjusted starting dose due to sodium drop (hyponatremia), dizziness, and fall risk.",
        "food_balance": "Take with or without food (taking with food may reduce nausea). Maintain balanced nutrition and avoid alcohol while on therapy.",
        "overdose_problems": "Overdose can cause serotonin syndrome (fever, agitation, stiff muscles, fast heart rate), severe drowsiness, nausea/vomiting, seizures, and heart rhythm changes. Call emergency services.",
    },
    "Ofloxacin": {
        "drug_class": "Fluoroquinolone Antibiotic",
        "child_guidance": "Not routinely recommended for children due to potential joint/tendon risks unless no safer specialist option exists.",
        "adult_guidance": "Prescription-only dosing adjusted by infection site and kidney function; complete the prescribed course.",
        "senior_guidance": "Higher risk of tendon rupture, confusion, QT prolongation, and blood sugar changes; renal dose check required.",
        "food_balance": "Stay well hydrated. Avoid taking oral doses at the same time as dairy products, calcium-fortified juices, antacids, or iron/zinc supplements (separate as advised by pharmacist).",
        "overdose_problems": "Overdose may cause nausea, dizziness, confusion, seizures, tendon/CNS effects, and heart rhythm disturbances. Seek immediate emergency medical evaluation.",
    },
    "Pregabalin": {
        "drug_class": "Gabapentinoid (CNS Agent)",
        "child_guidance": "Pediatric dosing strictly specialist-directed by weight and specific indication (e.g., adjunctive seizures).",
        "adult_guidance": "Prescription-only individualized dose adjusted for kidney function; taper gradually to avoid withdrawal.",
        "senior_guidance": "Higher risk of dizziness, falls, swelling, and sedation; kidney-function-based adjustment usually required.",
        "food_balance": "May be taken with or without food. Maintain a balanced diet (monitor fluid/weight gain) and strictly avoid alcohol or sedative substances.",
        "overdose_problems": "Overdose can cause extreme drowsiness, confusion, agitation, restlessness, seizures, and dangerously slow breathing (especially with opioids/alcohol). Seek emergency help immediately.",
    },
    "Escitalopram": {
        "drug_class": "SSRI Antidepressant",
        "child_guidance": "Only for approved pediatric/adolescent indications under specialist care with close mood/safety monitoring.",
        "adult_guidance": "Individualized prescription dose once daily; taper gradually under medical supervision when discontinuing.",
        "senior_guidance": "Lower maximum clinician-directed dosing due to QT-prolongation, low sodium, and dizziness risk.",
        "food_balance": "May be taken with or without food (consistent daily routine helps). Avoid alcohol and maintain balanced hydration and nutrition.",
        "overdose_problems": "Overdose risks include serotonin syndrome (agitation, fever, rapid heart rate, rigidity), dizziness, seizures, low blood pressure, and abnormal heart rhythm (QT prolongation). Call emergency services.",
    },
    "Fusidic acid": {
        "drug_class": "Antibiotic (Topical / Systemic)",
        "child_guidance": "Prescription-only dose adjusted by age, weight, and formulation (cream vs oral/IV); follow pediatrician directions.",
        "adult_guidance": "Formulation-specific dosing for bacterial skin/systemic infections; complete full prescribed duration.",
        "senior_guidance": "Monitor liver function during systemic therapy and check for interactions (especially statins).",
        "food_balance": "Oral formulations may be taken with food to ease stomach discomfort. Maintain balanced nutrition and stay hydrated; avoid alcohol excess.",
        "overdose_problems": "Excess systemic dosing can cause severe nausea, vomiting, abdominal pain, diarrhea, and potential liver injury (jaundice). Seek prompt medical evaluation.",
    },
    "Ropinirole": {
        "drug_class": "Dopamine Agonist",
        "child_guidance": "Not established for routine pediatric use; specialist evaluation required if considered.",
        "adult_guidance": "Prescription-only gradual titration individualized by condition (Parkinson's or RLS); do not stop abruptly.",
        "senior_guidance": "Monitor closely for sudden sleepiness, hallucinations, confusion, and blood pressure drops causing falls.",
        "food_balance": "May be taken with or without food (taking with food helps nausea; high-fat meals may slow peak absorption). Avoid alcohol and stay hydrated.",
        "overdose_problems": "Overdose can cause severe nausea/vomiting, dizziness, fainting (low blood pressure), agitation, hallucinations, chest pain, and extreme sleepiness. Seek emergency care.",
    },
    "Paclitaxel": {
        "drug_class": "Taxane Chemotherapy (IV Only)",
        "child_guidance": "Strictly specialist pediatric oncology protocols only; intensive organ and blood-count monitoring.",
        "adult_guidance": "Hospital IV infusion dosed by oncology team using body surface area, liver function, and lab counts.",
        "senior_guidance": "Higher risk of low blood counts, peripheral neuropathy, and fatigue; close specialist dose tailoring required.",
        "food_balance": "Maintain hydration and small, balanced high-protein cooked meals; avoid raw/unwashed foods when immunity/WBC counts are low, and avoid grapefruit products unless cleared by oncology team.",
        "overdose_problems": "Medical emergency: severe bone marrow suppression (bleeding/life-threatening infections), severe nerve damage, dangerous allergic/infusion reactions, and severe mucositis.",
    },
    "Pramipexole": {
        "drug_class": "Dopamine Agonist",
        "child_guidance": "Not routinely approved/recommended for children; specialist neurological guidance required.",
        "adult_guidance": "Prescription-only individualized titration adjusted for kidney function; never stop suddenly.",
        "senior_guidance": "Increased risk of orthostatic hypotension, dizziness, falls, confusion, and hallucinations; renal check essential.",
        "food_balance": "Take with or without food (meals can reduce nausea). Stay hydrated and avoid alcohol or sedating drugs.",
        "overdose_problems": "Overdose may trigger severe nausea, vomiting, restlessness, hallucinations, abnormal involuntary movements, low blood pressure, and extreme drowsiness. Seek emergency medical care.",
    },
    "Amphotericin B": {
        "drug_class": "Polyene Antifungal (IV / Specialist)",
        "child_guidance": "Hospital pediatric infectious-disease dosing by weight and formulation; continuous kidney/electrolyte monitoring.",
        "adult_guidance": "Strict specialist IV dosing based on fungal infection severity, formulation, and kidney function.",
        "senior_guidance": "Substantial risk of kidney injury, electrolyte loss, and infusion reactions; close lab monitoring required.",
        "food_balance": "Maintain adequate hydration and balanced potassium/magnesium intake only under medical supervision; regular lab monitoring guides electrolyte replacement.",
        "overdose_problems": "Medical emergency: potentially fatal cardiac arrest/arrhythmias, severe kidney failure, critical potassium/magnesium drops, and severe infusion toxicity. Immediate emergency hospital care required.",
    },
    "Olanzapine": {
        "drug_class": "Atypical Antipsychotic",
        "child_guidance": "Specialist psychiatry dosing only for approved adolescent indications; monitor weight, lipids, and blood glucose.",
        "adult_guidance": "Prescription-only individualized dose; follow clinician guidance and avoid abrupt discontinuation.",
        "senior_guidance": "Boxed warning for dementia-related psychosis; increased sedation, fall, metabolic, and stroke risk.",
        "food_balance": "May be taken with or without food. Emphasize balanced fiber/protein, limit refined sugars and excess calories to offset weight gain, and avoid alcohol.",
        "overdose_problems": "Overdose can cause agitation, slurred speech, severe drowsiness/coma, rapid heart rate, blood pressure swings, abnormal heart rhythm, and breathing suppression. Call emergency care immediately.",
    },
    "Risperidone": {
        "drug_class": "Atypical Antipsychotic",
        "child_guidance": "Specialist-prescribed weight-based pediatric dosing for approved indications; monitor metabolic health and movement effects.",
        "adult_guidance": "Individualized prescription titration based on diagnosis and tolerability; never adjust without clinician advice.",
        "senior_guidance": "Use great caution in older adults (dementia-related psychosis warning); monitor falls, blood pressure, and kidney/liver status.",
        "food_balance": "May be taken with or without food. Follow a balanced, lower-sugar diet to help manage metabolic changes, stay hydrated, and avoid alcohol.",
        "overdose_problems": "Overdose may cause severe drowsiness, rapid heartbeat, low blood pressure, fainting, muscle stiffness/spasms, seizures, and heart rhythm changes. Seek immediate emergency help.",
    },
}


def main() -> None:
    nodes_df = pd.read_csv(DATA_DIR / "nodes.csv", usecols=["node_index", "node_type", "node_name"])
    edges_df = pd.read_csv(DATA_DIR / "edges.csv", usecols=["relation", "x_index", "y_index"])
    dis_feat_df = pd.read_csv(DATA_DIR / "disease_features.csv", usecols=["node_index", "mayo_symptoms"])

    name_map = dict(zip(nodes_df["node_index"], nodes_df["node_name"].astype(str)))
    drug_ids = set(nodes_df.loc[nodes_df["node_type"] == "drug", "node_index"])
    dis_symptoms = (
        dis_feat_df.groupby("node_index", sort=False)["mayo_symptoms"]
        .first()
        .dropna()
        .astype(str)
        .to_dict()
    )

    eff_df = edges_df[(edges_df["relation"] == "drug_effect") & (edges_df["x_index"].isin(drug_ids))]
    ind_df = edges_df[(edges_df["relation"] == "indication") & (edges_df["x_index"].isin(drug_ids))]
    prot_df = edges_df[(edges_df["relation"] == "drug_protein") & (edges_df["x_index"].isin(drug_ids))]

    eff_map = eff_df.groupby("x_index")["y_index"].apply(set).to_dict()
    ind_map = ind_df.groupby("x_index")["y_index"].apply(set).to_dict()
    prot_map = prot_df.groupby("x_index")["y_index"].apply(set).to_dict()

    scored = []
    for d_idx in drug_ids:
        ic = len(ind_map.get(d_idx, ()))
        ec = len(eff_map.get(d_idx, ()))
        pc = len(prot_map.get(d_idx, ()))
        if ic >= 1 and ec >= 1 and pc >= 1:
            scored.append((ic * 3 + ec + pc * 2, d_idx, ic, ec, pc))
    scored.sort(key=lambda x: x[0], reverse=True)
    top20 = scored[:20]

    fieldnames = [
        "rank",
        "node_index",
        "drug_name",
        "drug_class",
        "indication_count",
        "side_effect_count",
        "protein_count",
        "side_effects",
        "symptoms",
        "child_dosage_guidance",
        "adult_dosage_guidance",
        "senior_dosage_guidance",
        "food_balance_guidance",
        "overdose_problems",
        "data_source",
    ]

    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for rank, (_score, d_idx, ic, ec, pc) in enumerate(top20, start=1):
            d_name = name_map[d_idx]
            effects = sorted(name_map.get(e, str(e)) for e in eff_map.get(d_idx, set()))[:25]
            sym_entries = []
            seen = set()
            for dis_idx in sorted(ind_map.get(d_idx, set())):
                raw = dis_symptoms.get(dis_idx, "").strip()
                if raw and raw.lower() not in seen:
                    seen.add(raw.lower())
                    clean = raw.replace("\n", " ").strip()
                    if len(clean) > 160:
                        clean = clean[:157].rsplit(" ", 1)[0] + "..."
                    sym_entries.append(f"{name_map.get(dis_idx, dis_idx)}: {clean}")
                    if len(sym_entries) >= 5:
                        break

            ref = CLINICAL_REFERENCE.get(d_name, {})
            writer.writerow(
                {
                    "rank": rank,
                    "node_index": d_idx,
                    "drug_name": d_name,
                    "drug_class": ref.get("drug_class", "Unavailable in reference"),
                    "indication_count": ic,
                    "side_effect_count": ec,
                    "protein_count": pc,
                    "side_effects": " | ".join(effects),
                    "symptoms": " | ".join(sym_entries),
                    "child_dosage_guidance": ref.get("child_guidance", ""),
                    "adult_dosage_guidance": ref.get("adult_guidance", ""),
                    "senior_dosage_guidance": ref.get("senior_guidance", ""),
                    "food_balance_guidance": ref.get("food_balance", ""),
                    "overdose_problems": ref.get("overdose_problems", ""),
                    "data_source": "PrimeKG (side effects & symptoms) + Educational Drug-Class Safety Reference (no fabricated mg doses)",
                }
            )

    print(f"Created {OUT_CSV} with {len(top20)} drugs.")


if __name__ == "__main__":
    main()
