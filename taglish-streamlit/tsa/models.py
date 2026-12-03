"""Optional predictor that runs a fine-tuned Hugging Face sequence-classification model.

Needs `pip install -r requirements-models.txt` (torch and transformers). It is imported only when the
Upload page is set to use Hugging Face models, so the rest of the app runs without those packages.
"""
from __future__ import annotations

import os
import re
from typing import Optional


def parse_label_map(text: str) -> dict[int, str]:
    """'LABEL_0=negative, LABEL_1=positive' -> {0: 'neg', 1: 'pos'}. Also accepts '0=neg'."""
    out: dict[int, str] = {}
    for part in re.split(r"[,\n;]", text or ""):
        if "=" not in part:
            continue
        k, v = (x.strip().lower() for x in part.split("=", 1))
        m = re.search(r"(\d+)$", k)
        key = int(m.group(1)) if m else None
        lab = "pos" if v.startswith("pos") else "neg" if v.startswith("neg") else "neu" if v.startswith("neu") else None
        if key is not None and lab:
            out[key] = lab
    return out


def label_from_name(name: str) -> Optional[str]:
    n = str(name).lower()
    return "pos" if "pos" in n else "neg" if "neg" in n else "neu" if "neu" in n else None


class HFClassifier:
    """Wraps AutoModelForSequenceClassification. `predict` returns (label, score) per text,
    where score = P(positive) - P(negative), so it lines up with the rule-based scorers."""

    def __init__(self, model_id: str, label_map_text: str = "", max_length: int = 128, batch_size: int = 32,
                 display_name: str = ""):
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except ImportError as e:  # pragma: no cover - depends on the user's environment
            raise ImportError("Install the model extras first: pip install -r requirements-models.txt") from e
        self._torch = torch
        self.max_length = max_length
        self.batch_size = batch_size
        self.name = display_name or os.path.basename(model_id.rstrip("/\\")) or model_id
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_id)
        self.model.eval()
        id2label = {int(k): v for k, v in self.model.config.id2label.items()}
        self.map = parse_label_map(label_map_text) or {i: label_from_name(n) for i, n in id2label.items()}
        if any(self.map.get(i) is None for i in id2label):
            raise ValueError(
                "Could not tell which output means positive, neutral, or negative. "
                "Fill the label map, for example: LABEL_0=negative, LABEL_1=positive"
            )

    def predict(self, texts: list[str]) -> list[tuple[str, float]]:
        torch = self._torch
        out: list[tuple[str, float]] = []
        with torch.no_grad():
            for i in range(0, len(texts), self.batch_size):
                batch = texts[i:i + self.batch_size]
                enc = self.tokenizer(batch, padding=True, truncation=True, max_length=self.max_length,
                                     return_tensors="pt")
                probs = torch.softmax(self.model(**enc).logits, dim=-1).tolist()
                for row in probs:
                    by = {"pos": 0.0, "neu": 0.0, "neg": 0.0}
                    for idx, p in enumerate(row):
                        by[self.map[idx]] += p
                    lab = max(by, key=by.get)
                    out.append((lab, by["pos"] - by["neg"]))
        return out
