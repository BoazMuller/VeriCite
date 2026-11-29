"""Zero-shot NLI baseline (D12) and E4 confidence source (iv).

A local DeBERTa-v3 model trained on MNLI/FEVER/ANLI (default
``MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli``), run through sentence-transformers'
``CrossEncoder`` on the best available device, like the reranker.

* Premise = the evidence passages joined in document order; hypothesis = the statement with
  citation markers removed. Pairs are truncated to ``max_length`` (512) tokens; the long
  premise is what gets cut.
* ``logits()`` returns raw logits in the model's own label order. ``nli_label_map`` maps the
  model's ``id2label`` names (entailment / neutral / contradiction) to ACCURATE / IRRELEVANT /
  NOT_ACCURATE **by name, never by index**, because label order differs between NLI models.
* ``predict()`` gives the mapped label, the softmax and the max probability.

The model loads lazily on first use; tests inject a fake model and ``id2label``.
"""

from __future__ import annotations

import functools
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from vericite.retrieval.query import strip_citations
from vericite.schemas import Passage

DEFAULT_NLI_MODEL = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
NLI_TO_LABEL = {
    "entailment": "ACCURATE",
    "neutral": "IRRELEVANT",
    "contradiction": "NOT_ACCURATE",
}


def nli_label_map(id2label: Mapping[int | str, str]) -> list[str]:
    """Coarse label for each logit column, from the model's id2label names."""
    n = len(id2label)
    out = []
    for i in range(n):
        name = id2label.get(i, id2label.get(str(i)))  # type: ignore[call-overload]
        if name is None:
            raise ValueError(f"id2label has no entry for index {i}: {dict(id2label)}")
        key = str(name).strip().lower()
        if key not in NLI_TO_LABEL:
            raise ValueError(f"unknown NLI label {name!r}; expected {sorted(NLI_TO_LABEL)}")
        out.append(NLI_TO_LABEL[key])
    if len(set(out)) != len(out):
        raise ValueError(f"id2label maps two indices to the same class: {dict(id2label)}")
    return out


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = np.asarray(logits, dtype=float) / temperature
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def premise_text(evidence: Sequence[Passage]) -> str:
    return " ".join(" ".join(p.text.split()) for p in evidence)


def hypothesis_text(statement: str) -> str:
    return strip_citations(statement)


@dataclass
class NLIPrediction:
    labels: list[str]
    probs: np.ndarray  # (n, 3) in the model's column order
    max_prob: np.ndarray  # (n,)
    columns: list[str]  # coarse label per column


@functools.cache
def _load_cross_encoder(model_name: str, device: str, max_length: int):
    import torch
    from sentence_transformers import CrossEncoder

    # Identity activation: predict() returns raw logits; softmax / temperature are applied here.
    return CrossEncoder(
        model_name, device=device, max_length=max_length, activation_fn=torch.nn.Identity()
    )


@functools.cache
def _id2label_from_hub(model_name: str) -> dict[int, str]:
    from transformers import AutoConfig

    return {int(k): v for k, v in AutoConfig.from_pretrained(model_name).id2label.items()}


class NLIClassifier:
    def __init__(
        self,
        model_name: str = DEFAULT_NLI_MODEL,
        *,
        device: str | None = None,
        max_length: int = 512,
        batch_size: int = 16,
        model: Any = None,
        id2label: Mapping[int | str, str] | None = None,
    ):
        self.name = model_name
        self._device = device
        self.max_length = max_length
        self.batch_size = batch_size
        self._model = model
        self._id2label = dict(id2label) if id2label is not None else None

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any], **kw: Any) -> NLIClassifier:
        n = cfg.get("nli", {})
        return cls(
            n.get("model", DEFAULT_NLI_MODEL),
            max_length=n.get("max_length", 512),
            batch_size=n.get("batch_size", 16),
            **kw,
        )

    @property
    def device(self) -> str:
        if self._device is None:
            from vericite.retrieval.dense import best_device

            self._device = best_device()
        return self._device

    @property
    def model(self) -> Any:
        if self._model is None:
            self._model = _load_cross_encoder(self.name, self.device, self.max_length)
        return self._model

    @property
    def columns(self) -> list[str]:
        if self._id2label is None:
            self._id2label = _id2label_from_hub(self.name)
        return nli_label_map(self._id2label)

    def logits(self, premises: Sequence[str], hypotheses: Sequence[str]) -> np.ndarray:
        """Raw logits, shape (n, 3), in the model's column order."""
        if len(premises) != len(hypotheses):
            raise ValueError("premises and hypotheses must have the same length")
        if not premises:
            return np.zeros((0, len(self.columns)))
        out = self.model.predict(
            list(zip(premises, hypotheses, strict=True)),
            batch_size=self.batch_size,
            show_progress_bar=False,
        )
        return np.asarray(out, dtype=float).reshape(len(premises), -1)

    def predict_logits(self, logits: np.ndarray, temperature: float = 1.0) -> NLIPrediction:
        cols = self.columns
        probs = softmax(logits, temperature) if len(logits) else np.zeros((0, len(cols)))
        idx = probs.argmax(axis=1) if len(probs) else np.zeros(0, dtype=int)
        return NLIPrediction(
            labels=[cols[i] for i in idx],
            probs=probs,
            max_prob=probs.max(axis=1) if len(probs) else np.zeros(0),
            columns=cols,
        )

    def predict(
        self, statements: Sequence[str], evidence: Sequence[Sequence[Passage]]
    ) -> NLIPrediction:
        premises = [premise_text(e) for e in evidence]
        hypotheses = [hypothesis_text(s) for s in statements]
        return self.predict_logits(self.logits(premises, hypotheses))
