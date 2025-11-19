import joblib
import numpy as np
from sentence_transformers import SentenceTransformer

import csv
from pathlib import Path

FEEDBACK_PATH = Path("feedback.csv")

def save_feedback(text: str, predicted: str, true_label: str):
    is_new = not FEEDBACK_PATH.exists()
    with FEEDBACK_PATH.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if is_new:
            writer.writerow(["text", "predicted_level", "true_level"])
        writer.writerow([text, predicted, true_label])

class XGBUrgencyClassifier:
    def __init__(self, model_path: str = "priority_model_v2.pkl"):
        artifact = joblib.load(model_path)

        self.model = artifact["model"]
        self.label_map = artifact["label_map"]
        self.inv_label_map = artifact["inv_label_map"]
        self.embed_model = SentenceTransformer(artifact["embedding_model_name"])

    def classify(self, text: str):
        vec = self.embed_model.encode([text])

        proba = self.model.predict_proba(vec)[0]
        pred_id = int(np.argmax(proba))
        level = self.inv_label_map[pred_id]
        score = float(proba[pred_id] * 100)

        return {"level": level, "score": score, "proba": proba}
