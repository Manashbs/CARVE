"""
scripts/precompute_features.py
Pre-computes H_pred, S_cons, R_gap, query embeddings, rel, fd, cons,
and frozen M5 P_hall for all training examples.
Run ONCE before joint training. Output: data/processed/features_{split}.jsonl

Usage:
    python scripts/precompute_features.py --config configs/config.yaml \
        --m5_ckpt outputs/checkpoints/m5_best.pt --split train
"""
import argparse, json, os
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from configs.config import load_config
from data.dataset_builder import load_jsonl, CARVEExample
from utils.utils import get_logger, set_seed

logger = get_logger(__name__)


def precompute(cfg, device, m5_ckpt_path, split="train"):
    set_seed(cfg.project.seed)

    split_map = {"train": cfg.data.processed_train,
                 "val":   cfg.data.processed_val,
                 "test":  cfg.data.processed_test}
    in_path  = split_map[split]
    out_path = os.path.join("data/processed", f"features_{split}.jsonl")

    if not os.path.exists(in_path):
        logger.error(f"Dataset not found: {in_path}. Run dataset_builder first.")
        return

    examples = load_jsonl(in_path)
    logger.info(f"Pre-computing features for {len(examples)} {split} examples...")

    # ── Load models ──────────────────────────────────────────
    from transformers import AutoModelForCausalLM, AutoTokenizer, DPRQuestionEncoder, DPRQuestionEncoderTokenizer
    from sentence_transformers import SentenceTransformer
    import faiss, math, spacy

    logger.info("Loading LLM...")
    tok  = AutoTokenizer.from_pretrained(cfg.llm.model_name)
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    llm  = AutoModelForCausalLM.from_pretrained(
        cfg.llm.model_name, torch_dtype=torch.float16, device_map="auto").eval()

    logger.info("Loading SBERT...")
    sbert = SentenceTransformer(cfg.m1.sbert_model, device=str(device))

    logger.info("Loading DPR...")
    dpr_tok = DPRQuestionEncoderTokenizer.from_pretrained(cfg.m2.dpr_query_encoder)
    dpr_enc = DPRQuestionEncoder.from_pretrained(cfg.m2.dpr_query_encoder).to(device).eval()

    logger.info("Loading FAISS index...")
    idx = faiss.read_index(cfg.m1.faiss_index_path); idx.nprobe = cfg.m1.faiss_nprobe

    logger.info("Loading SpaCy...")
    nlp = spacy.load(cfg.m2.spacy_model)

    # ── Load M5 (frozen) ─────────────────────────────────────
    from models.m5_detector.hallucination_detector import build_detector
    from utils.utils import load_checkpoint
    detector = build_detector(cfg, device)
    if os.path.exists(m5_ckpt_path):
        ckpt = load_checkpoint(m5_ckpt_path, device)
        detector.load_state_dict(ckpt["model_state"])
        logger.info(f"Loaded M5 from {m5_ckpt_path}")
    detector.eval()
    for p in detector.parameters(): p.requires_grad_(False)

    os.makedirs("data/processed", exist_ok=True)

    with open(out_path, "w") as out_f:
        for ex in tqdm(examples, desc=f"Precompute {split}"):
            feat = {}

            # ── H_pred ──────────────────────────────────────
            with torch.no_grad():
                inputs = tok(ex.query, return_tensors="pt", truncation=True, max_length=512).to(device)
                logits = llm(**inputs).logits[0]
                p      = torch.softmax(logits, dim=-1)
                H      = -(p * torch.log(p.clamp(1e-10))).sum(-1).mean().item()
                feat["h_pred"] = float(np.clip(H / math.log(cfg.m1.vocab_size), 0, 1))

            # ── S_cons ──────────────────────────────────────
            if feat["h_pred"] > cfg.m1.scons_threshold:
                inputs2 = tok(ex.query, return_tensors="pt", truncation=True, max_length=256).to(device)
                samples = []
                with torch.no_grad():
                    for _ in range(cfg.llm.n_cons_samples):
                        out = llm.generate(**inputs2, max_new_tokens=64, do_sample=True,
                                           temperature=cfg.llm.temperature_sample,
                                           pad_token_id=tok.eos_token_id)
                        samples.append(tok.decode(out[0][inputs2["input_ids"].shape[1]:], skip_special_tokens=True))
                embs   = sbert.encode(samples, convert_to_tensor=True, normalize_embeddings=True)
                n      = embs.shape[0]
                mask   = torch.triu(torch.ones(n,n,device=embs.device), diagonal=1)
                sim_mat= (F.normalize(embs,dim=-1) @ F.normalize(embs,dim=-1).T)
                feat["s_cons"] = float(sim_mat[mask.bool()].mean().item())
            else:
                feat["s_cons"] = 1.0

            # ── R_gap ────────────────────────────────────────
            with torch.no_grad():
                di = dpr_tok(ex.query, return_tensors="pt", truncation=True, max_length=256, padding=True).to(device)
                dout = dpr_enc(**di)
                emb  = dout.pooler_output if hasattr(dout,"pooler_output") else dout.last_hidden_state[:,0,:]
                q_np = F.normalize(emb, dim=-1).cpu().numpy().astype("float32")
                dist, _ = idx.search(q_np, k=1)
                feat["r_gap"] = float(np.clip(1.0 - float(dist[0][0]), 0, 1))

            # ── Query embedding (for M3 MLP) ─────────────────
            q_emb = sbert.encode([ex.query], normalize_embeddings=True)[0]
            feat["q_embed"] = q_emb.tolist()

            # ── GS components from context docs ──────────────
            docs = ex.context_docs or [""]
            d_embs = sbert.encode(docs, normalize_embeddings=True)
            # rel
            rel = ((d_embs @ q_emb + 1.0) / 2.0).clip(0, 1)
            # fd
            fd_counts = []
            for t in docs:
                d_ = nlp(t[:256]); c = 0
                for tk in d_:
                    if tk.pos_=="VERB":
                        hs = any(ch.dep_ in {"nsubj","nsubjpass"} for ch in tk.children)
                        ho = any(ch.dep_ in {"dobj","pobj","attr"} for ch in tk.children)
                        if hs and ho: c+=1
                fd_counts.append(c)
            fd_arr = np.array(fd_counts, dtype=float); mx = fd_arr.max()
            fd  = (fd_arr / mx).clip(0,1) if mx > 0 else np.zeros(len(docs))
            # cons
            cen  = d_embs.mean(0); cen /= (np.linalg.norm(cen)+1e-10)
            cons = ((d_embs @ cen + 1.0) / 2.0).clip(0, 1)
            feat["rel"]  = rel.tolist()
            feat["fd"]   = fd.tolist()
            feat["cons"] = cons.tolist()

            # ── Frozen M5 P_hall ─────────────────────────────
            from models.m3_grounding.grounding_score import ScoredDoc
            from models.m2_retrieval.retrieval_engine import RetrievedDoc

            # Build mock ScoredDocs for M5 input
            mock_docs = [
                ScoredDoc(doc=type("D",(),{"text":t,"title":""})(),
                          gs=float(rel[i]), rel=float(rel[i]), fd=float(fd[i]),
                          cons=float(cons[i]), alpha=0.4, beta=0.3, gamma=0.3)
                for i,t in enumerate(docs)
            ]
            text_m5 = f"{ex.query} {detector.tokenizer.sep_token} {ex.answer} {detector.tokenizer.sep_token} " + \
                      " ".join(f"[DOC-{i+1}]: {sd.doc.text[:200]}" for i,sd in enumerate(mock_docs))
            enc_m5 = detector.tokenizer(text_m5, return_tensors="pt", truncation=True,
                                         max_length=cfg.m5.max_length, padding=True).to(device)
            with torch.no_grad():
                _, p_h = detector(**enc_m5)
            feat["p_hall_m5"] = float(p_h.item())
            feat["label"]     = ex.label

            out_f.write(json.dumps(feat) + "\n")

    logger.info(f"Saved features → {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",   default="configs/config.yaml")
    parser.add_argument("--m5_ckpt",  default="outputs/checkpoints/m5_best.pt")
    parser.add_argument("--split",    default="train", choices=["train","val","test"])
    args   = parser.parse_args()
    cfg    = load_config(args.config)
    device = torch.device(cfg.project.device)
    precompute(cfg, device, args.m5_ckpt, args.split)

if __name__ == "__main__":
    main()
