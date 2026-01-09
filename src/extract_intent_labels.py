import json
from pathlib import Path

DATA_ROOT = "/mnt/c/Users/DH-DUSTY2/Desktop/Vernice/data"
MANIFEST_FILEPATH = Path(f"{DATA_ROOT}/SpokenWOZ/processed_data/root_train_dev_manifest_HF.json")
OUTPUT_FILEPATH = Path(f"{DATA_ROOT}/SpokenWOZ/processed_data/intent_labels.json")

# Load manifest data
with open(MANIFEST_FILEPATH, "r", encoding="utf-8") as f:
    raw = json.load(f)


items = raw.get("data", raw)
dialog_acts = sorted({item["dialog_act"] for item in items if "dialog_act" in item})

# save to json file
with open(OUTPUT_FILEPATH, "w", encoding="utf-8") as f_out:
    json.dump(dialog_acts, f_out, indent=2, ensure_ascii=False)

print(f"Saved {len(dialog_acts)} intent labels to: {OUTPUT_FILEPATH}")
