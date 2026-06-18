"""
pipeline/carve_pipeline.py
───────────────────────────
The main CARVE pipeline — orchestrates M1 → M2 → M3 → M4 → M5 → M6.
"""

from __future__ import annotations
import time
from typing import Optional

import torch

from configs.config import CARVEConfig
from models.m1_uncertainty.uncertainty_estimator import (
    UncertaintyEstimator, build_uncertainty_estimator
)
from models.m2_retrieval.retrieval_engine import (
    AdaptiveRetrievalEngine, build_retrieval_engine
)
from models.m3_grounding.grounding_score import (
    GroundingScorer, build_grounding_scorer
)
from models.m4_generator.generator import (
    ConfidenceConditionedGenerator, build_generator
)
from models.m5_detector.hallucination_detector import (
    HallucinationDetector, build_detector
)
from models.m6_loop.verification_loop import (
    VerificationLoop, QueryExpander, CARVEOutput
)
from utils.utils import get_logger, measure_time

logger = get_logger(__name__)


class CARVEPipeline:
    """
    Full CARVE pipeline — single entry point for inference.

    Flow:
        query
          → M1: U_query, k, routing_tier
          → M2: retrieve k docs (dense + sparse + multi-hop)
          → M3: score & filter → D_filtered
          → M4: generate answer conditioned on D_filtered + U_query
          → M5: compute P_hall
          → M6: verify / loop if P_hall > theta
    """

    def __init__(self, m1, m2, m3, m4, m5, m6):
        self.m1 = m1
        self.m2 = m2
        self.m3 = m3
        self.m4 = m4
        self.m5 = m5
        self.m6 = m6

    def run(self, query: str) -> CARVEOutput:
        t_total = time.perf_counter()
        logger.info(f"\n{'='*60}\nQuery: {query}\n{'='*60}")

        with measure_time("M1"):
            u_output = self.m1.forward(query)
        with measure_time("M2"):
            retrieval_output = self.m2.retrieve(query=query, u_query=u_output.u_query)
        with measure_time("M3"):
            grounding_output = self.m3.score_documents(
                query=query, docs=retrieval_output.docs, u_query=u_output.u_query
            )
        with measure_time("M4"):
            gen_output = self.m4.generate(
                query=query,
                scored_docs=grounding_output.filtered_docs,
                uncertainty_tier=u_output.routing_tier,
            )
        with measure_time("M5"):
            det_output = self.m5.predict(
                query=query,
                answer=gen_output.answer,
                context_docs=grounding_output.filtered_docs,
            )

        final_output = self.m6.run(
            query=query,
            u_output=u_output,
            initial_retrieval=retrieval_output,
            initial_grounding=grounding_output,
            initial_generation=gen_output,
            initial_detection=det_output,
        )

        final_output.latency_ms = (time.perf_counter() - t_total) * 1000
        logger.info(
            f"FINAL | P_hall={final_output.p_hall:.4f} "
            f"tier={final_output.routing_tier} "
            f"loop_iters={final_output.n_loop_iterations} "
            f"latency={final_output.latency_ms:.0f}ms"
        )
        return final_output


def build_pipeline(cfg: CARVEConfig, device: torch.device) -> CARVEPipeline:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    logger.info(f"Loading LLM: {cfg.llm.model_name}")
    llm_tokenizer = AutoTokenizer.from_pretrained(cfg.llm.model_name)
    if llm_tokenizer.pad_token is None:
        llm_tokenizer.pad_token = llm_tokenizer.eos_token

    llm = AutoModelForCausalLM.from_pretrained(
        cfg.llm.model_name,
        torch_dtype=torch.float16 if cfg.project.mixed_precision else torch.float32,
        device_map="auto",
    )
    llm.eval()

    m1 = build_uncertainty_estimator(cfg, device)
    m2 = build_retrieval_engine(cfg, device)
    m3 = build_grounding_scorer(cfg, device)
    m4 = build_generator(cfg, llm, llm_tokenizer, device)
    m5 = build_detector(cfg, device)

    expander = QueryExpander(
        model=llm,
        tokenizer=llm_tokenizer,
        device=device,
        expansion_prompt=cfg.m6.expansion_prompt,
        max_new_tokens=80,
    )
    m6 = VerificationLoop(
        retriever=m2, grounding_scorer=m3, generator=m4,
        detector=m5, query_expander=expander,
        r_max=cfg.m6.r_max, theta_hall=cfg.m6.theta_hall,
    )

    logger.info("CARVE pipeline ready.")
    return CARVEPipeline(m1, m2, m3, m4, m5, m6)
