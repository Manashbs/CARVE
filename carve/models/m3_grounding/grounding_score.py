"""
models/m3_grounding/grounding_score.py
Module 3: GS(d_i) = α·rel + β·fd + γ·cons
(α,β,γ) = softmax(W_gs·[U_query; φ_q(q)] + b_gs)  ← learned MLP
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import List, Tuple
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from sentence_transformers import SentenceTransformer
from utils.utils import get_logger, measure_time
logger = get_logger(__name__)

@dataclass
class ScoredDoc:
    doc: object; gs: float; rel: float; fd: float; cons: float
    alpha: float; beta: float; gamma: float

@dataclass
class GroundingOutput:
    scored_docs: List[ScoredDoc]; filtered_docs: List[ScoredDoc]
    weights: Tuple[float, float, float]


class GSWeightMLP(nn.Module):
    """2-layer MLP: [U_query; φ_q] → softmax → (α,β,γ)"""
    def __init__(self, q_dim=384, hidden=64, n_layers=2, dropout=0.1):
        super().__init__()
        layers = []; d = 1 + q_dim
        for _ in range(n_layers - 1):
            layers += [nn.Linear(d, hidden), nn.LayerNorm(hidden), nn.ReLU(), nn.Dropout(dropout)]
            d = hidden
        layers.append(nn.Linear(d, 3))
        self.net = nn.Sequential(*layers)
        # Bias initialisation → (0.45, 0.30, 0.25) at startup
        last = [m for m in self.net if isinstance(m, nn.Linear)][-1]
        with torch.no_grad():
            last.bias.copy_(torch.log(torch.tensor([0.45, 0.30, 0.25]) + 1e-8))
            nn.init.zeros_(last.weight)

    def forward(self, u: torch.Tensor, q_emb: torch.Tensor) -> torch.Tensor:
        if u.dim() == 1: u = u.unsqueeze(1)
        return F.softmax(self.net(torch.cat([u, q_emb], dim=1)), dim=-1)  # [B,3]


def _rel(q_emb, doc_embs):
    return ((doc_embs @ q_emb + 1.0) / 2.0).clip(0.0, 1.0)

def _fd(texts, nlp):
    counts = []
    for t in texts:
        doc = nlp(t[:512]); c = 0
        for tok in doc:
            if tok.pos_ == "VERB":
                has_s = any(ch.dep_ in {"nsubj","nsubjpass"} for ch in tok.children)
                has_o = any(ch.dep_ in {"dobj","pobj","attr"} for ch in tok.children)
                if has_s and has_o: c += 1
        counts.append(c)
    a = np.array(counts, dtype=float); mx = a.max()
    return (a / mx).clip(0,1) if mx > 0 else np.zeros(len(texts))

def _cons(doc_embs):
    if doc_embs.shape[0] == 1: return np.array([1.0])
    cen = doc_embs.mean(0); cen /= (np.linalg.norm(cen) + 1e-10)
    return ((doc_embs @ cen + 1.0) / 2.0).clip(0, 1)


class GroundingScorer(nn.Module):
    def __init__(self, sbert, device, q_dim=384, hidden=64, n_layers=2,
                 dropout=0.1, gs_threshold=0.5, spacy_model="en_core_web_sm"):
        super().__init__()
        self.sbert=sbert; self.device=device; self.thr=gs_threshold
        self.weight_mlp = GSWeightMLP(q_dim, hidden, n_layers, dropout)
        self._spacy_model=spacy_model; self._nlp=None

    def _get_nlp(self):
        if self._nlp is None:
            import spacy; self._nlp = spacy.load(self._spacy_model)
        return self._nlp

    def _embed(self, texts):
        return self.sbert.encode(texts, convert_to_numpy=True, normalize_embeddings=True,
                                 batch_size=32, show_progress_bar=False)

    def score_documents(self, query, docs, u_query) -> GroundingOutput:
        if not docs:
            return GroundingOutput([], [], (0.45, 0.30, 0.25))
        texts = [d.text for d in docs]
        with measure_time("sbert"):
            q_emb = self._embed([query])[0]; d_embs = self._embed(texts)
        with measure_time("gs_components"):
            rel = _rel(q_emb, d_embs)
            fd  = _fd(texts, self._get_nlp())
            con = _cons(d_embs)
        q_t = torch.tensor(q_emb, dtype=torch.float32, device=self.device).unsqueeze(0)
        u_t = torch.tensor([u_query], dtype=torch.float32, device=self.device)
        with torch.no_grad():
            w = self.weight_mlp(u_t, q_t)[0].tolist()
        a, b, g = w
        gs = (a*rel + b*fd + g*con).clip(0,1)
        scored = sorted([
            ScoredDoc(doc=d, gs=float(gs[i]), rel=float(rel[i]), fd=float(fd[i]),
                      cons=float(con[i]), alpha=a, beta=b, gamma=g)
            for i,d in enumerate(docs)
        ], key=lambda x: x.gs, reverse=True)
        filtered = [s for s in scored if s.gs >= self.thr] or [scored[0]]
        logger.info(f"M3 | α={a:.3f} β={b:.3f} γ={g:.3f} scored={len(scored)} filtered={len(filtered)}")
        return GroundingOutput(scored_docs=scored, filtered_docs=filtered, weights=(a,b,g))

    def forward(self, query, docs, u_query): return self.score_documents(query, docs, u_query)

    def forward_for_training(self, q_embs, u_queries, rel_s, fd_s, cons_s):
        w = self.weight_mlp(u_queries, q_embs)
        return (w[:,0:1]*rel_s + w[:,1:2]*fd_s + w[:,2:3]*cons_s).clamp(0,1)


def build_grounding_scorer(cfg, device):
    sbert = SentenceTransformer(cfg.m3.sbert_model, device=str(device))
    dim   = sbert.get_sentence_embedding_dimension()
    return GroundingScorer(sbert, device, dim, cfg.m3.mlp_hidden_dim,
                           cfg.m3.mlp_layers, cfg.m3.mlp_dropout,
                           cfg.m3.gs_threshold, cfg.m3.spacy_model)
