# Voxtral & Qwen3 Audio → Intent Classification (vLLM)

This repository contains experiments for **speech-based intent classification** using two large multimodal models:

- **Voxtral-Mini-3B**  
  → Runs **locally** using **Docker + vLLM**
- **Qwen3-Omni-30B-A3B-Instruct**  
  → Runs on a **remote server** using a **Python virtual environment**, connecting to a vLLM endpoint

Both pipelines operate on the same **JSON manifest format** and support:
- batch inference
- intent prediction storage
- automatic evaluation (Exact Match, SBERT, BERTScore)
- a Gradio demo (Qwen3)

---

## Repository structure

```

.
├── src/
│   ├── app_gradio.py              # Gradio demo (Qwen3)
│   ├── audio_constraint_gen.py    # Voxtral batch inference
│   ├── compute_metrics.py         # Evaluation metrics
│   ├── data_loader.py             # Manifest loader (HF datasets)
│   ├── extract_intent_labels.py   # Extract unique intent labels
│   ├── qwen3.py                   # Qwen3 (kebab-case intent labels)
│   ├── qwen3_ver2.py              # Qwen3 (freeform intent, ATC-style)
│   └── test_vlm_keyword_spotting.py
├── docker-compose.yml
├── Dockerfile
├── requirements.txt
└── README.md

````

---

## Execution overview

| Model    | Where it runs | Environment | vLLM Endpoint |
|---------|---------------|-------------|---------------|
| Voxtral | Local machine | Docker      | `voxtral-vllm:8000` |
| Qwen3   | Server        | Python venv | `192.168.100.32:8000` |

---

## 1. Voxtral (LOCAL) — Docker workflow

### Purpose
Run **Voxtral-Mini-3B** locally using Docker and evaluate intent classification performance.

### Start Docker containers

```bash
docker compose build
docker compose up -d
````

Enter the container:

```bash
docker exec -it voxtral-vllm-main bash
```

> Your dataset **must be mounted to `/data`** inside the container.

---

### Run Voxtral batch inference

Inside the container:

```bash
python src/audio_constraint_gen.py
```

What this script does:

* Reads a manifest from:

  ```
  /data/SpokenWOZ/processed_data/root_test_manifest_HF.json
  ```
* Sends audio to Voxtral via vLLM
* Saves predictions to:

  ```
  /data/SpokenWOZ/evaluation/voxtral-mini-6/intent_predictions.json
  ```
* Computes and saves metrics:

  ```
  /data/SpokenWOZ/evaluation/voxtral-mini-6/evaluation_metrics.json
  ```

---

## 2. Qwen3 (SERVER) — Python virtual environment

### Purpose

Run **Qwen3-Omni-30B-A3B-Instruct** on a **server GPU**, without Docker.

---

### Create virtual environment

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

### Run Qwen3 (kebab-case intent labels)

```bash
python src/qwen3.py
```

Behavior:

* Uses vLLM endpoint: `192.168.100.32:8000`
* Outputs **structured intent labels** (e.g. `restaurant-inform`)
* Saves predictions + metrics to:

  ```
  SpokenWOZ/evaluation/Qwen3-3/
  ```

---

### Run Qwen3 (freeform intent, ATC-style)

```bash
python src/qwen3_ver2.py
```

Behavior:

* Uses **ATC aviation context**
* Outputs **freeform natural-language intents**
* Saves predictions to:

  ```
  SpokenWOZ/evaluation/Qwen3-5/intent_predictions.json
  ```

> Metrics are not computed for freeform intent by default.

---

## Gradio demo (Qwen3)

Launch the interactive demo:

```bash
python src/app_gradio.py
```

Features:

* Upload or record audio
* Sends audio to Qwen3 via vLLM
* Displays predicted intent (freeform)

Environment variables (optional):

```bash
export VLLM_ENDPT="192.168.100.32:8000"
export MODEL_NAME="Qwen3-Omni-30B-A3B-Instruct"
```

The app runs on:

```
http://localhost:7860
```

---

## Data format

All scripts expect a **JSON manifest** with the following structure:

```json
{
  "data": [
    {
      "audio": { "path": "/path/to/audio.wav" },
      "dialog_act": "restaurant-inform"
    }
  ]
}
```

* Loaded using HuggingFace `load_dataset("json", field="data")`
* `dialog_act` is treated as the ground-truth intent label

---

## Metrics

Implemented in `compute_metrics.py`:

* **Exact Match Accuracy**
* **SBERT semantic similarity** (all-MiniLM-L6-v2, scaled to [0,1])
* **BERTScore F1**
* Runtime (seconds)

These metrics are automatically computed for:

* Voxtral
* Qwen3 (kebab-case intent)

---

## Utility scripts

### Extract intent labels

```bash
python src/extract_intent_labels.py
```

* Reads a training manifest
* Extracts unique `dialog_act` values
* Saves them to `intent_labels.json`

---

## Key notes

* Voxtral **must** run inside Docker (local GPU / environment isolation)
* Qwen3 **must** run on the server (model too large for local)
* Both models use **OpenAI-compatible vLLM APIs**
* Dataset paths differ between Docker (`/data/...`) and local/server (`/mnt/c/...`)

---
