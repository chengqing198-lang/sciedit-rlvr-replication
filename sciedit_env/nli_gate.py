"""Optional bidirectional entailment on cloud accelerators or an injected scorer."""
import math
import os
import platform
from pathlib import Path


def require_cloud_gpu():
    if os.name == "nt" or platform.system() != "Linux" or platform.machine().lower() not in {"x86_64", "aarch64"}:
        raise RuntimeError("A Linux accelerator worker is required")
    explicit = any(os.environ.get(k) == "1" for k in ("PAPER8_DGX_SPARK", "PAPER8_CLOUD_JOB"))
    managed = Path("/content").is_dir() or any(os.environ.get(k) for k in
                                               ("COLAB_RELEASE_TAG", "AWS_EXECUTION_ENV", "VERTEX_PRODUCT"))
    if not (explicit or managed):
        raise RuntimeError("Select a cloud or DGX worker")
    import torch
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
        raise RuntimeError("An Ampere or newer CUDA device is required")
    return torch


def large_memory_worker(torch):
    return os.environ.get("PAPER8_DGX_SPARK") == "1" or torch.cuda.get_device_properties(0).total_memory >= 90 * 2**30


class EntailmentGate:
    def __init__(self, scorer=None, tau_entail=.85, tau_contra=.10):
        if not all(0 <= p <= 1 for p in (tau_entail, tau_contra)):
            raise ValueError("Probability thresholds must lie in [0,1]")
        self.scorer = scorer
        self.tau_entail = tau_entail
        self.tau_contra = tau_contra

    def _load(self):
        torch = require_cloud_gpu()
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        name = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
        tokenizer = AutoTokenizer.from_pretrained(name)
        model = AutoModelForSequenceClassification.from_pretrained(name, torch_dtype=torch.bfloat16)
        model.requires_grad_(False).eval().to("cuda")
        labels = {label.lower(): int(i) for i, label in model.config.id2label.items()}

        @torch.inference_mode()
        def predict(first, second):
            batch = tokenizer(first, second, return_tensors="pt", truncation=False)
            if batch.input_ids.shape[-1] > model.config.max_position_embeddings:
                return 0., 1.
            probs = model(**batch.to("cuda")).logits[0].float().softmax(-1)
            return float(probs[labels["entailment"]]), float(probs[labels["contradiction"]])
        return predict

    def passes(self, source, candidate):
        if self.scorer is None:
            self.scorer = self._load()
        pairs = [self.scorer(source, candidate), self.scorer(candidate, source)]
        return all(math.isfinite(e) and math.isfinite(c) and self.tau_entail <= e <= 1
                   and 0 <= c <= self.tau_contra for e,c in pairs)
