"""
models/m1_uncertainty/uncertainty_estimator.py
Module 1: U_query = w1·H̃_pred + w2·(1−S_cons) + w3·R_gap
Weights [w1,w2,w3] are learned end-to-end via hallucination loss.
"""
from __future__ import annotations
import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

import faiss
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForCausalLM

from utils.utils import get_logger, entropy_from_logits, mean_pairwise_cosine, measure_time

logger = get_logger(__name__)


@dataclass
class UncertaintyOutput:
    u_query: float
    h_pred_norm: float
    s_cons: float
    r_gap: float
    routing_tier: str
    k: int


class UQueryWeights(nn.Module):
    """Learnable [w1,w2,w3] via softmax — constrained to sum=1."""
    def __init__(self, w_init: List[float]):
        super().__init__()
        self.log_weights = nn.Parameter(torch.log(torch.tensor(w_init, dtype=torch.float32) + 1e-8))

    @property
    def weights(self) -> torch.Tensor:
        return F.softmax(self.log_weights, dim=0)

    def forward(self, h: torch.Tensor, one_minus_s: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
        w = self.weights
        return (w[0]*h + w[1]*one_minus_s + w[2]*r).clamp(0.0, 1.0)


class PredictiveEntropyEstimator:
    """Single forward pass → mean normalised token entropy over prompt positions."""
    def __init__(self, model, tokenizer, vocab_size, device):
        self.model = model; self.tokenizer = tokenizer
        self.vocab_size = vocab_size; self.device = device
        self.model.eval()

    @torch.no_grad()
    def compute(self, query: str) -> float:
        inputs = self.tokenizer(query, return_tensors="pt", truncation=True, max_length=512).to(self.device)
        logits = self.model(**inputs).logits[0]           # [T, |V|]
        H = entropy_from_logits(logits, dim=-1).mean().item()
        return float(np.clip(H / math.log(self.vocab_size), 0.0, 1.0))


class SelfConsistencyEstimator:
    """n=5 samples at τ=0.8 → mean pairwise SBERT cosine similarity."""
    def __init__(self, model, tokenizer, sbert, n_samples, temperature, device, threshold=0.2):
        self.model=model; self.tokenizer=tokenizer; self.sbert=sbert
        self.n=n_samples; self.tau=temperature; self.device=device; self.thr=threshold

    def compute(self, query: str, h_pred_norm: float) -> float:
        if h_pred_norm <= self.thr: return 1.0
        inputs = self.tokenizer(query, return_tensors="pt", truncation=True, max_length=256).to(self.device)
        samples = []
        self.model.eval()
        with torch.no_grad():
            for _ in range(self.n):
                out = self.model.generate(**inputs, max_new_tokens=128, do_sample=True,
                                          temperature=self.tau, pad_token_id=self.tokenizer.eos_token_id)
                gen = out[0][inputs["input_ids"].shape[1]:]
                samples.append(self.tokenizer.decode(gen, skip_special_tokens=True))
        embs = self.sbert.encode(samples, convert_to_tensor=True, device=str(self.device), normalize_embeddings=True)
        return float(np.clip(mean_pairwise_cosine(embs).item(), 0.0, 1.0))


class RetrievalGapEstimator:
    """R_gap = 1 − max cosine similarity to nearest document in FAISS index."""
    def __init__(self, faiss_index, encoder, tokenizer, device):
        self.index=faiss_index; self.encoder=encoder; self.tokenizer=tokenizer; self.device=device

    @torch.no_grad()
    def compute(self, query: str) -> float:
        inputs = self.tokenizer(query, return_tensors="pt", truncation=True,
                                max_length=256, padding=True).to(self.device)
        out = self.encoder(**inputs)
        emb = out.pooler_output if hasattr(out, "pooler_output") else out.last_hidden_state[:,0,:]
        q_np = F.normalize(emb, dim=-1).cpu().numpy().astype("float32")
        dist, _ = self.index.search(q_np, k=1)
        return float(np.clip(1.0 - float(dist[0][0]), 0.0, 1.0))


def compute_k(u: float, k_min: int, k_max: int, t_low: float, t_high: float) -> int:
    if u < t_low: return k_min
    if u > t_high: return k_max
    frac = (u - t_low) / (t_high - t_low)
    return int(np.clip(k_min + math.floor(frac * (k_max - k_min)), k_min, k_max))

def routing_tier(u: float, t_low: float, t_high: float) -> str:
    return "low" if u < t_low else "high" if u > t_high else "medium"


class UncertaintyEstimator(nn.Module):
    def __init__(self, llm, llm_tokenizer, sbert, faiss_index, dpr_encoder, dpr_tokenizer,
                 device, w_init=None, vocab_size=32000, n_cons=5, tau=0.8,
                 scons_thr=0.2, theta_low=0.3, theta_high=0.7, k_min=3, k_max=10):
        super().__init__()
        if w_init is None: w_init = [0.4, 0.3, 0.3]
        self.weights = UQueryWeights(w_init)
        self.hp = PredictiveEntropyEstimator(llm, llm_tokenizer, vocab_size, device)
        self.sc = SelfConsistencyEstimator(llm, llm_tokenizer, sbert, n_cons, tau, device, scons_thr)
        self.rg = RetrievalGapEstimator(faiss_index, dpr_encoder, dpr_tokenizer, device)
        self.t_low=theta_low; self.t_high=theta_high
        self.k_min=k_min; self.k_max=k_max; self.device=device

    def forward(self, query: str) -> UncertaintyOutput:
        with measure_time("H_pred"): h = self.hp.compute(query)
        with measure_time("S_cons"): s = self.sc.compute(query, h)
        with measure_time("R_gap"):  r = self.rg.compute(query)
        h_t = torch.tensor([h], device=self.device)
        s_t = torch.tensor([1.0 - s], device=self.device)
        r_t = torch.tensor([r], device=self.device)
        u = self.weights(h_t, s_t, r_t).item()
        k = compute_k(u, self.k_min, self.k_max, self.t_low, self.t_high)
        tier = routing_tier(u, self.t_low, self.t_high)
        logger.info(f"M1 | H={h:.3f} S={s:.3f} R={r:.3f} → U={u:.3f} tier={tier} k={k}")
        return UncertaintyOutput(u_query=u, h_pred_norm=h, s_cons=s, r_gap=r, routing_tier=tier, k=k)

    def forward_for_training(self, h_preds, s_conss, r_gaps) -> torch.Tensor:
        return self.weights(h_preds, 1.0 - s_conss, r_gaps)


def build_uncertainty_estimator(cfg, device):
    from transformers import AutoModelForCausalLM, AutoTokenizer, DPRQuestionEncoder, DPRQuestionEncoderTokenizer
    llm_tok = AutoTokenizer.from_pretrained(cfg.llm.model_name)
    if llm_tok.pad_token is None: llm_tok.pad_token = llm_tok.eos_token
    llm = AutoModelForCausalLM.from_pretrained(cfg.llm.model_name,
          torch_dtype=torch.float16 if cfg.project.mixed_precision else torch.float32,
          device_map="auto").eval()
    sbert = SentenceTransformer(cfg.m1.sbert_model, device=str(device))
    dpr_tok = DPRQuestionEncoderTokenizer.from_pretrained(cfg.m2.dpr_query_encoder)
    dpr_enc = DPRQuestionEncoder.from_pretrained(cfg.m2.dpr_query_encoder).to(device).eval()
    idx = faiss.read_index(cfg.m1.faiss_index_path); idx.nprobe = cfg.m1.faiss_nprobe
    return UncertaintyEstimator(llm, llm_tok, sbert, idx, dpr_enc, dpr_tok, device,
        w_init=cfg.m1.w_init, vocab_size=cfg.m1.vocab_size,
        n_cons=cfg.llm.n_cons_samples, tau=cfg.llm.temperature_sample,
        scons_thr=cfg.m1.scons_threshold, theta_low=cfg.m1.theta_low,
        theta_high=cfg.m1.theta_high, k_min=cfg.m2.k_min, k_max=cfg.m2.k_max)
