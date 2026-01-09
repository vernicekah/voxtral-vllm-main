#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Voxtral keyword-spotting runner with sliding keyword chunks, compression, and parallel processing.

- Compress keywords to reduce prompt size
- Uses sliding windows for keyword chunks
- Aggregates detected keywords per audio
- Processes chunks in parallel to speed up inference
"""

import base64
import os
import json
from tqdm import tqdm
from pathlib import Path
from typing import List, Dict, Iterator
from openai import OpenAI
from pydantic import BaseModel
import re
import concurrent.futures

# -------------------------
# Configuration
# -------------------------
VLLM_ENDPT = "voxtral-vllm:8000"
MODEL_NAME = "mistralai/Voxtral-Mini-3B-2507"
MANIFEST_FILEPATH = "/home/nicholas/datasets/mms/mms_set_2/test_split/test_manifest_with_entities_mini.json"
KEYWORD_LIST_PATH = "/home/nicholas/datasets/mms/mms_set_2/test_split/extracted_entities.json"

KEYWORD_CHUNK_SIZE = 100
KEYWORD_SLIDE_STEP = 50  # overlapping chunks
MIN_KEYWORD_LEN = 2      # filter out very short noisy words
MAX_WORKERS = 6           # parallel threads

# -------------------------
# Utilities
# -------------------------
def load_manifest_nemo(input_manifest_path: str) -> List[Dict[str, str]]:
    with open(input_manifest_path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]

def export_splits(manifest_dir: str, data_list: List[Dict[str, str]]) -> None:
    with open(manifest_dir, "w", encoding="utf-8") as f:
        for data in data_list:
            f.write(json.dumps(data, ensure_ascii=False) + "\n")

def encode_audio_base64(audio_path: str) -> str:
    return base64.b64encode(Path(audio_path).read_bytes()).decode("utf-8")

def compress_keywords(keywords: List[str]) -> List[str]:
    cleaned = set()
    for kw in keywords:
        kw = kw.strip().lower()
        if len(kw) >= MIN_KEYWORD_LEN:
            kw = re.sub(r'\s+', ' ', kw)
            cleaned.add(kw)
    return sorted(cleaned)

def sliding_chunks(lst: List, chunk_size: int, step: int) -> Iterator[List]:
    for i in range(0, len(lst), step):
        yield lst[i:i + chunk_size]

# -------------------------
# Pydantic Schema
# -------------------------
class AudioKeywordSpottingResponse(BaseModel):
    detected_keywords: List[str]
    notes: str = ""

# -------------------------
# Prompt Builder (Enhanced)
# -------------------------
def build_prompt_audio_only_keyword_spotting(keywords: List[str]) -> str:
    keywords_str = ", ".join(f'"{kw}"' for kw in keywords)
    prompt = f"""
You are an audio-only keyword spotting expert for aviation and maritime radio communications.
You will be given:
- A list of target keywords.
- One audio clip (sent as an audio attachment).

Task:
Listen carefully to the audio and detect which of the listed keywords are clearly spoken.

Guidelines:
1. Detect keywords even if spoken quickly, with slight background noise, or slight accent/pronunciation variations.
2. Consider likely variants or common alternative spellings of the keywords in speech.
3. Do NOT guess keywords that are not present.
4. Ignore filler words, common phrases, and unintelligible background chatter.
5. If a keyword is partially spoken or unclear, do not count it.
6. Focus only on the listed keywords.
7. Provide short notes explaining which keywords were detected or if noise affected detection.
8. Keep all the detected keywords in CAPS

Target keywords:
[{keywords_str}]

Output format (strict JSON):
{{
  "detected_keywords": ["<keyword1>", "<keyword2>", ...],
  "notes": "short reasoning, e.g., 'Detected 5 keywords clearly; minor background static'"
}}
"""
    return prompt.strip()

# -------------------------
# Postprocessing
# -------------------------
def fix_json_output(raw_output: str, chunk_keywords: List[str]) -> Dict:
    try:
        parsed = json.loads(raw_output)
    except (json.JSONDecodeError, TypeError):
        return {"detected_keywords": [], "notes": "Failed to parse JSON output."}

    detected = parsed.get("detected_keywords", [])
    if not isinstance(detected, list):
        detected = []

    filtered = [kw for kw in detected if isinstance(kw, str) and kw in chunk_keywords]
    notes = parsed.get("notes", "")
    return {"detected_keywords": filtered, "notes": str(notes)}

# -------------------------
# Voxtral / vLLM Inference
# -------------------------
def run_voxtral_audio_analysis(client: OpenAI, model_name: str, audio_b64: str, prompt: str) -> str:
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "input_audio", "input_audio": {"data": audio_b64, "format": "wav"}},
            ],
        }
    ]
    response = client.chat.completions.create(
        model=model_name,
        messages=messages,
        temperature=0.0,
        frequency_penalty=1.5,
        presence_penalty=0.0,
        response_format={"type": "json_object"},
    )
    return response.choices[0].message.content

# -------------------------
# Chunk Worker (for parallel processing)
# -------------------------
def process_chunk(client, model_name, audio_b64, chunk, chunk_idx):
    prompt = build_prompt_audio_only_keyword_spotting(chunk)
    try:
        raw_output = run_voxtral_audio_analysis(client, model_name, audio_b64, prompt)
        fixed = fix_json_output(raw_output, chunk)
        validated = AudioKeywordSpottingResponse(**fixed)
        return {"detected": validated.detected_keywords, "notes": validated.notes}
    except Exception as exc:
        return {"detected": [], "notes": f"chunk{chunk_idx}:error:{exc}"}

# -------------------------
# Main
# -------------------------
def main():
    client = OpenAI(api_key="EMPTY", base_url=f"http://{VLLM_ENDPT}/v1")

    data_list = load_manifest_nemo(MANIFEST_FILEPATH)
    with open(KEYWORD_LIST_PATH, "r", encoding="utf-8") as f:
        raw_keywords = json.load(f)
    
    all_keywords = compress_keywords(raw_keywords)

    for entry in tqdm(data_list, desc="Processing audio files"):
        audio_rel_path = entry.get("audio_filepath")
        if not audio_rel_path:
            entry.update({"detected_keywords": [], "notes": "missing audio_filepath"})
            continue

        audio_path = os.path.join(os.path.dirname(MANIFEST_FILEPATH), audio_rel_path)
        if not os.path.exists(audio_path):
            entry.update({"detected_keywords": [], "notes": "audio file missing"})
            continue

        audio_b64 = encode_audio_base64(audio_path)

        detected_overall = []
        notes_combined = []

        chunks = list(sliding_chunks(all_keywords, KEYWORD_CHUNK_SIZE, KEYWORD_SLIDE_STEP))

        with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            futures = [
                executor.submit(process_chunk, client, MODEL_NAME, audio_b64, chunk, idx)
                for idx, chunk in enumerate(chunks)
            ]
            for future in tqdm(concurrent.futures.as_completed(futures), total=len(chunks)):
                result = future.result()
                detected_overall.extend(result["detected"])
                if result["notes"]:
                    notes_combined.append(result["notes"])

        detected_overall = sorted(set(detected_overall))
        entry.update({
            "detected_keywords": detected_overall,
            "notes": " | ".join(notes_combined),
        })

        print("\n==================== AUDIO ANALYSIS RESULT ====================")
        print(f"Audio: {audio_rel_path}")
        print(f"Ground Truth: {entry.get('text', '')}")
        print(f"Spotted Entities: {entry.get('entities', [])}")
        print(f"Detected Keywords: {detected_overall}")
        print("===============================================================")

    export_path = MANIFEST_FILEPATH.replace(".json", "_voxtral_detected_keywords.json")
    export_splits(export_path, data_list)
    print(f"\n✅ Exported results to: {export_path}")


if __name__ == "__main__":
    main()
