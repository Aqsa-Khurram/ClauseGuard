"""Thin wrapper around a fine-tuned Hugging Face text classifier."""


class HFClassifier:
    def __init__(self, model_dir):
        import torch
        from transformers import pipeline
        self.pipe = pipeline(
            "text-classification", model=str(model_dir), tokenizer=str(model_dir),
            truncation=True, max_length=256,
            device=0 if torch.cuda.is_available() else -1,
        )

    def predict(self, texts):
        """-> list of (label, confidence)"""
        if not texts:
            return []
        out = self.pipe(list(texts), batch_size=16)
        return [(o["label"], float(o["score"])) for o in out]
