"""
models/m2_retrieval/retrieval_engine.py
Module 2: Adaptive Retrieval — FAISS dense + BM25 sparse + RRF fusion + multi-hop.
"""
from __future__ import annotations
import json, math, os, pickle
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import faiss, numpy as np
import torch, torch.nn.functional as F
from utils.utils import get_logger, measure_time
logger = get_logger(__name__)

@dataclass
class RetrievedDoc:
    doc_id: str; text: str; title: str = ""; score: float = 0.0
    dense_rank: int = -1; sparse_rank: int = -1; is_multihop: bool = False

@dataclass
class RetrievalOutput:
    docs: List[RetrievedDoc]; k: int; u_query: float
    multihop_triggered: bool; entities_found: List[str] = field(default_factory=list)


class DenseRetriever:
    def __init__(self, faiss_index, passages, query_encoder, query_tokenizer, device):
        self.index=faiss_index; self.passages=passages
        self.encoder=query_encoder; self.tokenizer=query_tokenizer; self.device=device

    @torch.no_grad()
    def retrieve(self, query: str, k: int) -> List[RetrievedDoc]:
        inputs = self.tokenizer(query, return_tensors="pt", truncation=True,
                                max_length=256, padding=True).to(self.device)
        out = self.encoder(**inputs)
        emb = out.pooler_output if hasattr(out,"pooler_output") else out.last_hidden_state[:,0,:]
        q_np = F.normalize(emb, dim=-1).cpu().numpy().astype("float32")
        distances, indices = self.index.search(q_np, k)
        docs = []
        for rank,(score,idx) in enumerate(zip(distances[0].tolist(), indices[0].tolist())):
            if idx < 0 or idx >= len(self.passages): continue
            p = self.passages[idx]
            docs.append(RetrievedDoc(doc_id=str(p.get("id",idx)), text=p.get("text",""),
                                     title=p.get("title",""), score=float(score), dense_rank=rank))
        return docs


class BM25Retriever:
    def __init__(self, index_path: str, passages: List[Dict]):
        self.passages = passages; self._bm25 = None
        self._load_or_build(index_path)

    def _load_or_build(self, path):
        from rank_bm25 import BM25Okapi
        if os.path.exists(path):
            with open(path,"rb") as f: self._bm25 = pickle.load(f)
        else:
            logger.info("Building BM25 index...")
            tok = [p.get("text","").lower().split() for p in self.passages]
            self._bm25 = BM25Okapi(tok)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path,"wb") as f: pickle.dump(self._bm25, f)

    def retrieve(self, query: str, k: int) -> List[RetrievedDoc]:
        scores = self._bm25.get_scores(query.lower().split())
        top_idx = np.argsort(scores)[::-1][:k]
        docs = []
        for rank, idx in enumerate(top_idx):
            p = self.passages[int(idx)]
            docs.append(RetrievedDoc(doc_id=str(p.get("id",idx)), text=p.get("text",""),
                                     title=p.get("title",""), score=float(scores[idx]), sparse_rank=rank))
        return docs


def reciprocal_rank_fusion(dense, sparse, k_rrf=60, n_docs=10) -> List[RetrievedDoc]:
    scores: Dict[str,float] = {}; doc_map: Dict[str,RetrievedDoc] = {}
    for rank,doc in enumerate(dense, 1):
        scores[doc.doc_id] = scores.get(doc.doc_id, 0.0) + 1.0/(k_rrf+rank)
        doc.dense_rank = rank-1; doc_map[doc.doc_id] = doc
    for rank,doc in enumerate(sparse, 1):
        scores[doc.doc_id] = scores.get(doc.doc_id, 0.0) + 1.0/(k_rrf+rank)
        if doc.doc_id in doc_map: doc_map[doc.doc_id].sparse_rank = rank-1
        else: doc.sparse_rank = rank-1; doc_map[doc.doc_id] = doc
    out = []
    for did in sorted(scores, key=lambda d: scores[d], reverse=True)[:n_docs]:
        d = doc_map[did]; d.score = scores[did]; out.append(d)
    return out


class MultiHopExpander:
    def __init__(self, dense_retriever, spacy_model="en_core_web_sm", m=2, max_ents=5):
        self.dense=dense_retriever; self.m=m; self.max_ents=max_ents
        self._spacy_model=spacy_model; self._nlp=None

    def _get_nlp(self):
        if self._nlp is None:
            import spacy; self._nlp = spacy.load(self._spacy_model)
        return self._nlp

    def _extract_entities(self, text: str) -> List[str]:
        doc = self._get_nlp()(text[:1024]); seen = set(); ents = []
        for e in doc.ents:
            if e.label_ in {"PERSON","ORG","GPE","PRODUCT","EVENT","WORK_OF_ART"} and len(e.text.strip())>2:
                if e.text not in seen: seen.add(e.text); ents.append(e.text.strip())
        return ents

    def expand(self, primary_docs, top_n=3) -> Tuple[List[RetrievedDoc], List[str]]:
        ents = []; seen_ids = {d.doc_id for d in primary_docs}
        for doc in primary_docs[:top_n]: ents.extend(self._extract_entities(doc.text))
        ents = list(dict.fromkeys(ents))[:self.max_ents]
        extra = []
        for e in ents:
            for d in self.dense.retrieve(e, k=self.m):
                if d.doc_id not in seen_ids:
                    d.is_multihop = True; extra.append(d); seen_ids.add(d.doc_id)
        logger.info(f"Multi-hop: {len(ents)} entities → {len(extra)} extra docs")
        return extra, ents


class AdaptiveRetrievalEngine:
    def __init__(self, dense, sparse, multihop=None, k_min=3, k_max=10,
                 theta_low=0.3, theta_high=0.7, rrf_k=60, multihop_enabled=True):
        self.dense=dense; self.sparse=sparse; self.multihop=multihop
        self.k_min=k_min; self.k_max=k_max; self.t_low=theta_low; self.t_high=theta_high
        self.rrf_k=rrf_k; self.multihop_enabled=multihop_enabled

    def _k(self, u):
        if u < self.t_low: return self.k_min
        if u > self.t_high: return self.k_max
        frac = (u - self.t_low) / (self.t_high - self.t_low)
        return int(np.clip(self.k_min + math.floor(frac*(self.k_max-self.k_min)), self.k_min, self.k_max))

    def retrieve(self, query: str, u_query: float) -> RetrievalOutput:
        k = self._k(u_query); rk = min(k*2, 20)
        mh_trigger = self.multihop_enabled and self.multihop is not None and u_query > self.t_high
        with measure_time("dense"): dense_docs = self.dense.retrieve(query, k=rk)
        with measure_time("sparse"): sparse_docs = self.sparse.retrieve(query, k=rk)
        with measure_time("rrf"): fused = reciprocal_rank_fusion(dense_docs, sparse_docs, self.rrf_k, k)
        ents = []
        if mh_trigger:
            extra, ents = self.multihop.expand(fused[:3]); fused = fused + extra
        logger.info(f"M2 | u={u_query:.3f} k={k} fused={len(fused)} multihop={mh_trigger}")
        return RetrievalOutput(docs=fused, k=k, u_query=u_query, multihop_triggered=mh_trigger, entities_found=ents)


def load_passages(path):
    passages = []
    with open(path, encoding="utf-8") as f:
        for line in f: passages.append(json.loads(line.strip()))
    return passages


def build_retrieval_engine(cfg, device):
    from transformers import DPRQuestionEncoder, DPRQuestionEncoderTokenizer
    passages = load_passages(cfg.m2.passages_path)
    idx = faiss.read_index(cfg.m2.faiss_index_path); idx.nprobe = cfg.m1.faiss_nprobe
    dpr_tok = DPRQuestionEncoderTokenizer.from_pretrained(cfg.m2.dpr_query_encoder)
    dpr_enc = DPRQuestionEncoder.from_pretrained(cfg.m2.dpr_query_encoder).to(device).eval()
    dense  = DenseRetriever(idx, passages, dpr_enc, dpr_tok, device)
    sparse = BM25Retriever(cfg.m2.bm25_index_path, passages)
    mh = MultiHopExpander(dense, cfg.m2.spacy_model, cfg.m2.multihop_m, cfg.m2.multihop_max_entities) if cfg.m2.multihop_enabled else None
    return AdaptiveRetrievalEngine(dense, sparse, mh, cfg.m2.k_min, cfg.m2.k_max,
                                   cfg.m1.theta_low, cfg.m1.theta_high, cfg.m2.rrf_k, cfg.m2.multihop_enabled)
