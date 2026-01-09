import numpy as np
import time
from sentence_transformers import SentenceTransformer, util
from bert_score import score


sbert_model = SentenceTransformer("all-MiniLM-L6-v2")

def compute_metrics(pred_texts, label_texts):
    """
    pred_texts: List[str] – Voxtral predictions 
    label_texts: List[str] – ground-truth intents
    """

    t0 = time.perf_counter()

    # Clean up strings
    decoded_preds = [p.strip() for p in pred_texts] # list of predicted intent strings
    decoded_labels = [l.strip() for l in label_texts] # list of GT intent strings

    # ---- Exact Match Accuracy ----
    exact_matches = [
        int(p.lower() == l.lower()) for p, l in zip(decoded_preds, decoded_labels)
    ]
    acc = np.mean(exact_matches)

    # ---- SBERT  ----
    # sentence encoding
    pred_emb = sbert_model.encode(decoded_preds, convert_to_tensor=True, show_progress_bar=False)
    label_emb = sbert_model.encode(decoded_labels, convert_to_tensor=True, show_progress_bar=False)
    cosine_scores = util.cos_sim(pred_emb, label_emb) # range [-1,1]
    semantic_sim = np.mean([cosine_scores[i][i].item() for i in range(len(decoded_preds))]) # average semantic sim across dataset
    semantic_sim_01 = (semantic_sim + 1) / 2  # scale to [0,1]

    # ---- BERTScore ----
    # token level encoding
    P, R, F1 = score(decoded_preds, decoded_labels, lang="en", verbose=False)
    bert_f1 = F1.mean().item() # overall BERTScore F1 across the dataset

    t1 = time.perf_counter()
    metrics_runtime = round(t1 - t0, 6)

    return {
        "exact_match_accuracy": acc,
        "SBERT": semantic_sim_01,
        "bert_score_f1": bert_f1,
        "metrics_runtime_seconds": metrics_runtime,
    } 
