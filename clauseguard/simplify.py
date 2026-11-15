from .config import SIMPLIFIER_DIR, BASE_SIMPLIFIER, SIMPLIFY_PREFIX


class Simplifier:
    """Fine-tuned FLAN-T5-small. Falls back to the un-tuned base model."""

    def __init__(self, model_dir=SIMPLIFIER_DIR):
        import torch
        from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
        src = str(model_dir) if model_dir.exists() else BASE_SIMPLIFIER
        self.tuned = model_dir.exists()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(src)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(src).to(self.device).eval()

    def simplify(self, texts, max_new_tokens=128):
        import torch
        outs = []
        for i in range(0, len(texts), 8):
            batch = [SIMPLIFY_PREFIX + t for t in texts[i:i + 8]]
            enc = self.tok(batch, return_tensors="pt", padding=True,
                           truncation=True, max_length=384).to(self.device)
            with torch.no_grad():
                gen = self.model.generate(**enc, max_new_tokens=max_new_tokens,
                                          num_beams=4, no_repeat_ngram_size=3)
            outs += self.tok.batch_decode(gen, skip_special_tokens=True)
        return outs
