"""
evaluation/ablation.py — CARVE ablation study runner
Tests 5 variants: no_Uquery, no_GS, no_M5, no_loop, no_cal
Usage: python evaluation/ablation.py --config configs/config.yaml \
       --m5_ckpt outputs/checkpoints/m5_best.pt \
       --joint_ckpt outputs/checkpoints/joint_best.pt \
       --n_examples 500
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse, copy, json, time
from typing import Dict, List
import numpy as np
import torch
from tqdm import tqdm

from configs.config import load_config
from data.dataset_builder import load_jsonl
from pipeline.carve_pipeline import CARVEPipeline, build_pipeline
from evaluation.evaluate import rouge_l, expected_calibration_error
from utils.utils import get_logger, set_seed, load_checkpoint

logger = get_logger(__name__)


# ── Ablation patch wrappers ──────────────────────────────────

class StaticKWrapper:
    """CARVE_no_Uquery: forces k=5 for all queries."""
    def __init__(self, engine):
        self._engine = engine
    def retrieve(self, query, u_query):
        return self._engine.retrieve(query, u_query=0.5)

class NoGSWrapper:
    """CARVE_no_GS: passes all docs through without filtering."""
    def __init__(self, scorer):
        self._scorer = scorer
    def score_documents(self, query, docs, u_query):
        out = self._scorer.score_documents(query, docs, u_query)
        out.filtered_docs = out.scored_docs
        return out
    def forward(self, query, docs, u_query):
        return self.score_documents(query, docs, u_query)

class NoDetectorWrapper:
    """CARVE_no_M5: always returns P_hall=0, never triggers loop."""
    threshold = 0.5
    def predict(self, query, answer, context_docs):
        from models.m5_detector.hallucination_detector import DetectorOutput
        return DetectorOutput(p_hall=0.0, is_hallucinated=False, threshold=0.5)

class NoLoopWrapper:
    """CARVE_no_loop: runs M5 detection but never re-retrieves."""
    def __init__(self, loop):
        self._loop = loop
    def run(self, query, u_output, initial_retrieval, initial_grounding,
            initial_generation, initial_detection):
        from models.m6_loop.verification_loop import CARVEOutput, LoopIteration
        hist = [LoopIteration(r=0, query_used=query,
                              p_hall=initial_detection.p_hall,
                              answer=initial_generation.answer,
                              n_docs_retrieved=len(initial_retrieval.docs),
                              n_docs_filtered=len(initial_grounding.filtered_docs),
                              stop_reason="loop_disabled")]
        return CARVEOutput(
            query=query, answer=initial_generation.answer,
            p_hall=initial_detection.p_hall, u_query=u_output.u_query,
            routing_tier=u_output.routing_tier, k=u_output.k,
            gs_weights=initial_grounding.weights,
            n_docs_retrieved=len(initial_retrieval.docs),
            n_docs_filtered=len(initial_grounding.filtered_docs),
            loop_triggered=False, n_loop_iterations=0,
            loop_history=hist, stop_reason="loop_disabled", latency_ms=0.0)

def _set_uniform_weights(pipeline):
    """CARVE_no_cal: reset weights to uniform [1/3, 1/3, 1/3]."""
    with torch.no_grad():
        pipeline.m1.weights.log_weights.copy_(
            torch.log(torch.tensor([1/3, 1/3, 1/3], dtype=torch.float32) + 1e-8))


# ── Metrics ──────────────────────────────────────────────────

def aggregate(rows, gold_answers, gold_labels):
    phalls    = [r["p_hall"] for r in rows]
    answers   = [r["answer"] for r in rows]
    latencies = [r["latency_ms"] for r in rows]
    hall_rate = float(np.mean([p > 0.5 for p in phalls]))
    mean_rl   = float(np.mean([rouge_l(a, g) for a, g in zip(answers, gold_answers)]))
    ece       = expected_calibration_error(phalls, gold_labels)
    loop_pct  = float(np.mean([r.get("loop_triggered", False) for r in rows])) * 100
    return {
        "hallucination_rate": round(hall_rate, 4),
        "rouge_l":            round(mean_rl, 4),
        "ece":                round(ece, 4),
        "mean_latency_ms":    round(float(np.mean(latencies)), 1),
        "loop_trigger_pct":   round(loop_pct, 1),
        "n":                  len(rows),
    }


# ── Main ablation runner ─────────────────────────────────────

def run_ablations(cfg, device, m5_ckpt, joint_ckpt, examples, n_examples=500):
    examples    = examples[:n_examples]
    gold_ans    = [e.answer for e in examples]
    gold_labels = [e.label  for e in examples]

    # Build base pipeline once
    base = build_pipeline(cfg, device)
    if os.path.exists(m5_ckpt):
        ckpt = load_checkpoint(m5_ckpt, device)
        base.m5.load_state_dict(ckpt["model_state"])
    if os.path.exists(joint_ckpt):
        ckpt = load_checkpoint(joint_ckpt, device)
        base.m1.weights.load_state_dict(ckpt["w_module_state"])
        base.m3.weight_mlp.load_state_dict(ckpt["gs_mlp_state"])

    variants = {
        "CARVE_full":      lambda p: p,
        "CARVE_no_Uquery": lambda p: (setattr(p, "m2", StaticKWrapper(p.m2)), p)[1],
        "CARVE_no_GS":     lambda p: (setattr(p, "m3", NoGSWrapper(p.m3)), p)[1],
        "CARVE_no_M5":     lambda p: (setattr(p, "m5", NoDetectorWrapper()), p)[1],
        "CARVE_no_loop":   lambda p: (setattr(p, "m6", NoLoopWrapper(p.m6)), p)[1],
        "CARVE_no_cal":    lambda p: (_set_uniform_weights(p), p)[1],
    }

    all_results: Dict[str, dict] = {}

    for name, patch_fn in variants.items():
        logger.info(f"\n{'='*56}\nAblation: {name}\n{'='*56}")
        pipeline = copy.copy(base)
        pipeline = patch_fn(pipeline)

        rows = []
        for ex in tqdm(examples, desc=name):
            try:
                t0  = time.perf_counter()
                out = pipeline.run(ex.query)
                lat = (time.perf_counter() - t0) * 1000
                rows.append({"p_hall": out.p_hall, "answer": out.answer,
                             "latency_ms": lat, "loop_triggered": out.loop_triggered})
            except Exception as e:
                logger.warning(f"Error: {e}")
                rows.append({"p_hall": 0.5, "answer": "", "latency_ms": 0.0,
                             "loop_triggered": False})

        metrics = aggregate(rows, gold_ans, gold_labels)
        all_results[name] = metrics
        logger.info(f"{name}: hall={metrics['hallucination_rate']:.4f} "
                    f"rouge={metrics['rouge_l']:.4f} ece={metrics['ece']:.4f} "
                    f"lat={metrics['mean_latency_ms']:.0f}ms")

    # Print comparison table
    full = all_results.get("CARVE_full", {})
    logger.info("\n" + "="*72)
    logger.info(f"{'Variant':<22} {'Hall%':>7} {'ROUGE-L':>8} {'ECE':>7} "
                f"{'Lat(ms)':>9} {'ΔHall':>8}")
    logger.info("-"*72)
    for name, m in all_results.items():
        delta = m['hallucination_rate'] - full.get('hallucination_rate', 0)
        sign  = "+" if delta > 0 else ""
        logger.info(f"{name:<22} {m['hallucination_rate']:>7.4f} "
                    f"{m['rouge_l']:>8.4f} {m['ece']:>7.4f} "
                    f"{m['mean_latency_ms']:>9.1f} "
                    f"{sign}{delta:>7.4f}")
    logger.info("="*72)
    return all_results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",      default="configs/config.yaml")
    parser.add_argument("--m5_ckpt",     default="outputs/checkpoints/m5_best.pt")
    parser.add_argument("--joint_ckpt",  default="outputs/checkpoints/joint_best.pt")
    parser.add_argument("--split",       default="test", choices=["train","val","test"])
    parser.add_argument("--n_examples",  type=int, default=500)
    parser.add_argument("--output",      default="outputs/results/ablation_results.json")
    args   = parser.parse_args()
    cfg    = load_config(args.config)
    device = torch.device(cfg.project.device)
    set_seed(cfg.project.seed)

    split_map = {"train": cfg.data.processed_train,
                 "val":   cfg.data.processed_val,
                 "test":  cfg.data.processed_test}
    examples = load_jsonl(split_map[args.split])
    results  = run_ablations(cfg, device, args.m5_ckpt, args.joint_ckpt,
                             examples, args.n_examples)

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)
    logger.info(f"Ablation results saved → {args.output}")


if __name__ == "__main__":
    main()
