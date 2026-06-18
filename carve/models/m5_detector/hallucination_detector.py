"""
models/m5_detector/hallucination_detector.py
Module 5: DeBERTa-v3-base cross-encoder hallucination classifier.
Input:  [CLS] q [SEP] y [SEP] concat(D_filtered)
Output: P_hall ∈ [0,1]
Trained Stage 1 independently; frozen during Stage 2 joint training.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import List, Optional, Tuple
import torch, torch.nn as nn
from transformers import AutoTokenizer, DebertaV2ForSequenceClassification
from utils.utils import get_logger, measure_time
logger = get_logger(__name__)

@dataclass
class DetectorOutput:
    p_hall: float; is_hallucinated: bool; threshold: float


class HallucinationDetector(nn.Module):
    def __init__(self, model_name="microsoft/deberta-v3-base", max_length=512,
                 classifier_dropout=0.1, p_hall_threshold=0.5, device=None):
        super().__init__()
        self.max_length = max_length
        self.threshold  = p_hall_threshold
        self.device     = device or torch.device("cpu")
        self.tokenizer  = AutoTokenizer.from_pretrained(model_name)
        self.encoder    = DebertaV2ForSequenceClassification.from_pretrained(
            model_name, num_labels=1,
            hidden_dropout_prob=classifier_dropout,
            attention_probs_dropout_prob=classifier_dropout)

    def _build_input(self, query, answer, context_docs, max_ctx=1200):
        parts = []; total = 0
        for i, sd in enumerate(context_docs, 1):
            snip = f"[DOC-{i}]: {sd.doc.text.strip()[:400]}"
            if total + len(snip) > max_ctx: break
            parts.append(snip); total += len(snip)
        ctx = " ".join(parts)
        sep = self.tokenizer.sep_token
        return f"{query} {sep} {answer} {sep} {ctx}"

    def forward(self, input_ids, attention_mask, token_type_ids=None,
                labels=None) -> Tuple[Optional[torch.Tensor], torch.Tensor]:
        kw = dict(input_ids=input_ids, attention_mask=attention_mask)
        if token_type_ids is not None: kw["token_type_ids"] = token_type_ids
        logits = self.encoder(**kw).logits.squeeze(-1)   # [B]
        p_hall = torch.sigmoid(logits)
        loss   = nn.BCEWithLogitsLoss()(logits, labels.float()) if labels is not None else None
        return loss, p_hall

    @torch.no_grad()
    def predict(self, query, answer, context_docs) -> DetectorOutput:
        text = self._build_input(query, answer, context_docs)
        enc  = self.tokenizer(text, return_tensors="pt", truncation=True,
                              max_length=self.max_length, padding=True).to(self.device)
        with measure_time("detector"):
            _, p = self.forward(**enc)
        p_hall = p.item()
        logger.info(f"M5 | P_hall={p_hall:.4f} {'HALL' if p_hall>self.threshold else 'OK'}")
        return DetectorOutput(p_hall=p_hall, is_hallucinated=p_hall>self.threshold, threshold=self.threshold)

    def encode_batch(self, queries, answers, docs_list):
        texts = [self._build_input(q,a,d) for q,a,d in zip(queries,answers,docs_list)]
        return self.tokenizer(texts, return_tensors="pt", truncation=True,
                              max_length=self.max_length, padding=True)


def build_detector(cfg, device):
    return HallucinationDetector(cfg.m5.model_name, cfg.m5.max_length,
                                 cfg.m5.classifier_dropout, cfg.m5.p_hall_threshold, device).to(device)
