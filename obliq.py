# ---- 2. IMPORT LIBRARIES ----
from transformers import pipeline
import re

# ---- 3. LOAD IBM GRANITE MODEL FROM HUGGINGFACE ----
pipe = pipeline("text-generation", model="ibm-granite/granite-3.2-2b-instruct")

# ---- 4. EXTRACT DRUG DETAILS FROM TEXT ----
def extract_drug_info(text):
    prompt = f"""
You are a medical assistant. Extract structured drug information from the following medical note.

Output format:
- Drug Name: <name>
- Dosage: <dosage>
- Frequency: <frequency>
- Duration (if available): <duration>

Text:
{text}
"""
    messages = [{"role": "user", "content": prompt}]
    response = pipe(messages, max_new_tokens=300)
    return response

# ---- 5. MOCKED DRUG INTERACTIONS DB ----
# This is just for demo — real systems would use DrugBank, openFDA, etc.
drug_interactions = {
    ("Ibuprofen", "Lisinopril"): "Increased risk of kidney damage and elevated blood pressure.",
    ("Metformin", "Alcohol"): "May increase the risk of lactic acidosis.",
    ("Aspirin", "Warfarin"): "Increased risk of bleeding."
}

def check_interactions(drug_list):
    interactions_found = []
    for i in range(len(drug_list)):
        for j in range(i + 1, len(drug_list)):
            pair = (drug_list[i], drug_list[j])
            reverse_pair = (drug_list[j], drug_list[i])
            if pair in drug_interactions:
                interactions_found.append((pair, drug_interactions[pair]))
            elif reverse_pair in drug_interactions:
                interactions_found.append((reverse_pair, drug_interactions[reverse_pair]))
    return interactions_found

# ---- 6. AGE-BASED DOSAGE RECOMMENDATIONS (Simple Rules) ----
def check_age_based_dosage(drug_details, age):
    warnings = []
    for drug in drug_details:
        name = drug.get("name", "").lower()
        dosage = drug.get("dosage", "").lower()
        # Basic example logic
        if age < 12:
            if "ibuprofen" in name and "400mg" in dosage:
                warnings.append(f"High dose of Ibuprofen (400mg) for a child under 12.")
            if "metformin" in name:
                warnings.append(f"Metformin is not commonly recommended for children under 12.")
    return warnings

# ---- 7. ALTERNATIVE MEDICATION SUGGESTIONS ----
alternative_drugs = {
    "Ibuprofen": ["Acetaminophen", "Naproxen"],
    "Lisinopril": ["Losartan", "Enalapril"],
    "Metformin": ["Sitagliptin", "Glipizide"]
}

def suggest_alternatives(drug_name):
    return alternative_drugs.get(drug_name, ["No alternatives found."])

# ---- 8. PARSE STRUCTURED TEXT TO PYTHON OBJECT ----
def parse_structured_text(text):
    drugs = []
    lines = text.split("\n")
    current = {}
    for line in lines:
        if "Drug Name:" in line:
            current["name"] = line.split(":", 1)[1].strip()
        elif "Dosage:" in line:
            current["dosage"] = line.split(":", 1)[1].strip()
        elif "Frequency:" in line:
            current["frequency"] = line.split(":", 1)[1].strip()
        elif "Duration" in line:
            current["duration"] = line.split(":", 1)[1].strip()
            drugs.append(current)
            current = {}
    if current:
        drugs.append(current)
    return drugs

# ---- 9. FULL ANALYSIS FUNCTION ----
def analyze_prescription(text, age):
    print(">>> Extracting Drug Info...")
    extracted_output = extract_drug_info(text)
    extracted_text = extracted_output[0]["generated_text"] # Extract the generated text
    print("Raw Output:\n", extracted_text)

    drug_info = parse_structured_text(extracted_text)
    print("\n>>> Structured Drug Info:")
    for d in drug_info:
        print(d)

    drug_names = [d["name"] for d in drug_info]

    print("\n>>> Checking for Drug Interactions...")
    interactions = check_interactions(drug_names)
    if interactions:
        for pair, warning in interactions:
            print(f"⚠️ Interaction between {pair[0]} and {pair[1]}: {warning}")
            print(f"Suggested alternative to {pair[0]}: {suggest_alternatives(pair[0])}")
            print(f"Suggested alternative to {pair[1]}: {suggest_alternatives(pair[1])}")
    else:
        print("✅ No major interactions found.")

    print("\n>>> Checking Age-Based Dosage Warnings...")
    age_warnings = check_age_based_dosage(drug_info, age)
    if age_warnings:
        for w in age_warnings:
            print("⚠️", w)
    else:
        print("✅ Dosage seems appropriate for the given age.")

# ---- 10. TEST IT ----
# You can change this input
sample_text = """
Patient is currently taking:
- Metformin 500mg twice daily
- Lisinopril 10mg once daily
- Ibuprofen 400mg as needed for pain
"""
patient_age = 10

analyze_prescription(sample_text, patient_age)