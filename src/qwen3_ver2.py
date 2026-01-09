import base64
import json
import os
from pathlib import Path
from typing import Dict, List, Literal
from data_loader import load_manifest_dataset
from compute_metrics import compute_metrics

import tqdm
from openai import OpenAI
from pydantic import BaseModel


VLLM_ENDPT = "192.168.100.32:8000"
MODEL_NAME = "Qwen3-Omni-30B-A3B-Instruct"  

DATA_ROOT = "/mnt/c/Users/DH-DUSTY2/Desktop/Vernice/data/SpokenWOZ"
MANIFEST_FILEPATH = f"{DATA_ROOT}/processed_data/root_test_manifest_HF.json" # input manifest
OUTPUT_DIR = Path(f"{DATA_ROOT}/evaluation/Qwen3-5") # output folder
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

PREDICTIONS_FILE = OUTPUT_DIR / "intent_predictions.json"
EVAL_RESULTS_FILE = OUTPUT_DIR / "evaluation_metrics.json"


# Context:
# The audio contains aviation radio communication using ICAO-standard air traffic control (ATC) phraseology.
# The speaker may be an air traffic controller or a pilot.

text_prompt = """
You are an intent-classification assistant. You will receive an audio clip.

Context:
The audio contains aviation radio communication using ICAO-standard air traffic control (ATC) phraseology.
The speaker may be an air traffic controller or a pilot.

Your task:
1. Listen to the audio.
2. Identify the speaker's primary communicative intent.
3. Express the intent as a short freeform natural language phrase.

Rules: 
- Use only the audio content to decide the intent.
- Do not infer reasons, causes or motivations that are not spoken.
- Treat each audio clip as completely isolated.
- Do not assume previous context. 
- Use standard aviation wording; avoid specialized terms unless they are clearly stated.
- The output must have one top-level fields: 
    - "intent_freeform": short and concise natural-language description.
- If you cannot determine the intent, respond with:
    {
    "intent_freeform": ""
    }

Example response format:
{
  "intent_freeform": "The speaker is asking for profile information."
}

"""


class Response(BaseModel):
    # intent_label: str
    intent_freeform: str

def encode_audio_base64(audio_path):
    return base64.b64encode(Path(audio_path).read_bytes()).decode("utf-8")


def constrained_gen(audio_filepath, client, model_name) -> str:
    audio_b64 = encode_audio_base64(audio_filepath)

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": text_prompt},
                {
                    "type": "input_audio",
                    "input_audio": {"data": audio_b64, "format": "wav"},
                },
            ],
        }
    ]

    response = client.chat.completions.create(
        model=model_name,
        messages=messages,
        temperature=0.0,
        frequency_penalty=1.2,
        # response_format={
        #     "type": "json_schema",
        #     "schema": Response.model_json_schema(),
        # },  # not supported by vLLM, but openAI compatible
        # response_format={"type": "json_object"},
    )
    content = response.choices[0].message.content

    # try: 
    #     data = json.loads(content)
    # except json.JSONDecodeError:
    #     print("Failed to parse JSON response. Returning empty intent.")
    #     print(content)
    #     return {
    #         # "intent_label": "unknown", 
    #         "intent_freeform": "",
    #         "raw": content
    #         }
    
    # # if "intent_label" not in data:
    # #     print("Missing 'intent_label' field in response. Returning empty intent.")
    # #     data["intent_label"] = ""

    # if "intent_freeform" not in data:
    #     print("Missing 'intent_freeform' field in response. Returning empty intent.")
    #     data["intent_freeform"] = ""
    
    # return data

    if content.startswith("{") and "intent_freeform" in content:
        try:
            data = json.loads(content)
            content = (data.get("intent_freeform") or "").strip()
        except Exception:
            content = ""

    return content


if __name__ == "__main__":

    # Modify OpenAI's API key and API base to use vLLM's API server.
    openai_api_key = "EMPTY"
    openai_api_base = f"http://{VLLM_ENDPT}/v1"

    client = OpenAI(
        api_key=openai_api_key,
        base_url=openai_api_base,
    )
    models = client.models.list()
    model = models.data[0].id

    # --------- Load dataset from manifest ----------
    ds = load_manifest_dataset(MANIFEST_FILEPATH)

    # For metrics
    all_preds: list[str] = []
    all_labels: list[str] = []

    # For prediction manifest 
    new_data = []

    def docker_path_to_local(path: str) -> str:
        if path.startswith("/data"):
            return path.replace("/data", DATA_ROOT, 1)
        return path

    for entry in tqdm.tqdm(ds, desc="Running Qwen3 on manifest"):
        raw_audio_path = entry["audio"]["path"]  
        audio_path = docker_path_to_local(raw_audio_path) 
        gt_intent = entry["dialog_act"]

        # 1) Run QWEN3
        # pred_label = voxtral_resp["intent_label"]
        pred_freeform = constrained_gen(audio_path, client, MODEL_NAME)

        # 2) Store for metrics
        # all_preds.append(pred_label)
        all_labels.append(gt_intent)

        # 3) Build new entry with additional field
        entry_with_pred = dict(entry)
        # entry_with_pred["qwen3_output_label"] = pred_label
        entry_with_pred["qwen3_output_freeform"] = pred_freeform


        new_data.append(entry_with_pred)

    # --------- Save predictions to manifest ----------
    predictions_manifest = {"data": new_data}
    with PREDICTIONS_FILE.open("w", encoding="utf-8") as f:
        json.dump(predictions_manifest, f, indent=2, ensure_ascii=False)

    print(f"Saved predictions manifest to: {PREDICTIONS_FILE}")

    # --------- Compute & save evaluation metrics ----------
    # metrics = compute_metrics(all_preds, all_labels)

    # with EVAL_RESULTS_FILE.open("w", encoding="utf-8") as f:
    #     json.dump(metrics, f, indent=2, ensure_ascii=False)

    # print(f"Saved evaluation results to: {EVAL_RESULTS_FILE}")
    # print("Metrics:", metrics)