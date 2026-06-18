"""
evaluation/evaluate.py
Full CARVE evaluation pipeline.
Computes: hallucination_rate, alignscore (proxy), ECE, latency, ROUGE-L

Usage:
    python evaluation/evaluate.py --config configs/config.yaml \
        --m5_ckpt outputs/checkpoints/m5_best.pt \
        --joint_ckpt outputs/checkpoints/joint_best.pt \
        --split test
"""
import argparse, json, os, time
from dataclasses import dataclass
from typing import List
import numpy as np
import torch
from tqdm import tqdm

from configs.config import load_config
from data.dataset_builder import load_jsonl
from utils.utils import get_logger, set_seed

logger = get_logger(__name__)


# ─────────────────────────────────────────────────────────────
# Metric helpers
# ─────────────────────────────────────────────────────────────

def rouge_l(pred: str, ref: str) -> float:
    """Compute ROUGE-L F1 between two strings."""
    pred_toks = pred.lower().split()
    ref_toks  = ref.lower().split()
    if not pred_toks or not ref_toks: return 0.0
    # LCS via DP
    m, n = len(pred_toks), len(ref_toks)
    dp = [[0]*(n+1) for _ in range(m+1)]
    for i in range(1,m+1):
        for j in range(1,n+1):
            dp[i][j] = dp[i-1][j-1]+1 if pred_toks[i-1]==ref_toks[j-1] else max(dp[i-1][j],dp[i][j-1])
    lcs = dp[m][n]
    prec = lcs/m; rec = lcs/n
    return 2*prec*rec/(prec+rec) if (prec+rec)>0 else 0.0


def expected_calibration_error(confidences: List[float], labels: List[int],
                                n_bins: int = 10) -> float:
    """ECE: measures how well P_hall is calibrated to actual hallucination rate."""
    bins = np.linspace(0, 1, n_bins+1)
    ece  = 0.0; n = len(confidences)
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = [(lo <= c < hi) for c in confidences]
        if not any(mask): continue
        idx     = [i for i,m in enumerate(mask) if m]
        avg_con = np.mean([confidences[i] for i in idx])
        avg_acc = np.mean([labels[i] for i in idx])
        ece    += (len(idx)/n) * abs(avg_con - avg_acc)
    return float(ece)


def align_score_proxy(answer: str, context_docs: List[str]) -> float:
    """
    Lightweight proxy for AlignScore: fraction of answer bigrams
    that appear in at least one context document.
    Full AlignScore requires its own model; use this for fast eval.
    """
    def bigrams(text):
        toks = text.lower().split()
        return set(zip(toks[:-1], toks[1:]))
    ans_bg  = bigrams(answer)
    if not ans_bg: return 0.0
    ctx_bg  = set()
    for doc in context_docs: ctx_bg |= bigrams(doc)
    return len(ans_bg & ctx_bg) / len(ans_bg)


# ─────────────────────────────────────────────────────────────
# Per-example result
# ─────────────────────────────────────────────────────────────

@dataclass
class EvalResult:
    example_id:      str
    query:           str
    gold_answer:     str
    pred_answer:     str
    p_hall:          float
    is_hallucinated: bool
    u_query:         float
    routing_tier:    str
    loop_triggered:  bool
    n_loop_iters:    int
    rouge_l:         float
    align_score:     float
    latency_ms:      float
    stop_reason:     str


# ─────────────────────────────────────────────────────────────
# Evaluator
# ─────────────────────────────────────────────────────────────

class CARVEEvaluator:
    def __init__(self, pipeline):
        self.pipeline = pipeline

    def evaluate_dataset(self, examples, gold_key="answer") -> dict:
        results = []
        for ex in tqdm(examples, desc="Evaluating"):
            t0  = time.perf_counter()
            out = self.pipeline.run(ex.query)
            lat = (time.perf_counter() - t0) * 1000

            ctx_texts = ex.context_docs or []
            results.append(EvalResult(
                example_id      = ex.example_id,
                query           = ex.query,
                gold_answer     = ex.answer,
                pred_answer     = out.answer,
                p_hall          = out.p_hall,
                is_hallucinated = out.p_hall > self.pipeline.m5.threshold,
                u_query         = out.u_query,
                routing_tier    = out.routing_tier,
                loop_triggered  = out.loop_triggered,
                n_loop_iters    = out.n_loop_iterations,
                rouge_l         = rouge_l(out.answer, ex.answer),
                align_score     = align_score_proxy(out.answer, ctx_texts),
                latency_ms      = lat,
                stop_reason     = out.stop_reason,
            ))

        return self._aggregate(results)

    def _aggregate(self, results: List[EvalResult]) -> dict:
        n = len(results)
        if n == 0: return {}

        hall_rate    = np.mean([r.is_hallucinated for r in results])
        mean_phall   = np.mean([r.p_hall for r in results])
        mean_rouge   = np.mean([r.rouge_l for r in results])
        mean_align   = np.mean([r.align_score for r in results])
        mean_lat     = np.mean([r.latency_ms for r in results])
        mean_uquery  = np.mean([r.u_query for r in results])
        loop_pct     = np.mean([r.loop_triggered for r in results]) * 100

        ece = expected_calibration_error(
            [r.p_hall for r in results],
            [int(r.is_hallucinated) for r in results]
        )

        tier_counts = {}
        for r in results:
            tier_counts[r.routing_tier] = tier_counts.get(r.routing_tier, 0) + 1

        stop_counts = {}
        for r in results:
            stop_counts[r.stop_reason] = stop_counts.get(r.stop_reason, 0) + 1

        metrics = {
            "n_examples":        n,
            "hallucination_rate": float(hall_rate),
            "mean_p_hall":       float(mean_phall),
            "rouge_l":           float(mean_rouge),
            "align_score":       float(mean_align),
            "ece":               float(ece),
            "mean_latency_ms":   float(mean_lat),
            "mean_u_query":      float(mean_uquery),
            "loop_trigger_pct":  float(loop_pct),
            "routing_tiers":     tier_counts,
            "stop_reasons":      stop_counts,
        }

        logger.info("\n" + "="*60)
        logger.info("CARVE EVALUATION RESULTS")
        logger.info("="*60)
        for k, v in metrics.items():
            logger.info(f"  {k:30s}: {v}")
        logger.info("="*60)

        return {"metrics": metrics, "results": [vars(r) for r in results]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",      default="configs/config.yaml")
    parser.add_argument("--m5_ckpt",     default="outputs/checkpoints/m5_best.pt")
    parser.add_argument("--joint_ckpt",  default="outputs/checkpoints/joint_best.pt")
    parser.add_argument("--split",       default="test", choices=["train","val","test"])
    parser.add_argument("--max_examples",type=int, default=None)
    args = parser.parse_args()

    cfg    = load_config(args.config)
    device = torch.device(cfg.project.device)
    set_seed(cfg.project.seed)

    # Load test examples
    split_map = {"train": cfg.data.processed_train,
                 "val":   cfg.data.processed_val,
                 "test":  cfg.data.processed_test}
    examples = load_jsonl(split_map[args.split])
    if args.max_examples: examples = examples[:args.max_examples]

    # Build pipeline
    from pipeline.carve_pipeline import build_pipeline
    from utils.utils import load_checkpoint

    pipeline = build_pipeline(cfg, device)

    # Load M5 checkpoint
    if os.path.exists(args.m5_ckpt):
        ckpt = load_checkpoint(args.m5_ckpt, device)
        pipeline.m5.load_state_dict(ckpt["model_state"])
        logger.info(f"Loaded M5 from {args.m5_ckpt}")

    # Load joint checkpoint (M1 weights + M3 MLP)
    if os.path.exists(args.joint_ckpt):
        ckpt = load_checkpoint(args.joint_ckpt, device)
        pipeline.m1.weights.load_state_dict(ckpt["w_module_state"])
        pipeline.m3.weight_mlp.load_state_dict(ckpt["gs_mlp_state"])
        logger.info(f"Loaded joint weights from {args.joint_ckpt}")

    evaluator = CARVEEvaluator(pipeline)
    report    = evaluator.evaluate_dataset(examples)

    # Save results
    out_path = os.path.join(cfg.evaluation.results_dir, f"eval_{args.split}.json")
    os.makedirs(cfg.evaluation.results_dir, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    logger.info(f"Results saved → {out_path}")


if __name__ == "__main__":
    main()
