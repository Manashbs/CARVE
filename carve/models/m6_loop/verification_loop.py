"""
models/m6_loop/verification_loop.py
Module 6: Verification Loop
Stopping conditions:
  1. P_hall^(r) <= theta   → success
  2. r >= r_max            → budget
  3. P_hall^(r) >= prev    → stagnation
"""
from __future__ import annotations
import time
from dataclasses import dataclass, field
from typing import List, Optional
import torch
from utils.utils import get_logger, measure_time
logger = get_logger(__name__)

@dataclass
class LoopIteration:
    r: int; query_used: str; p_hall: float; answer: str
    n_docs_retrieved: int; n_docs_filtered: int
    stop_reason: Optional[str] = None

@dataclass
class CARVEOutput:
    query: str; answer: str; p_hall: float; u_query: float
    routing_tier: str; k: int; gs_weights: tuple
    n_docs_retrieved: int; n_docs_filtered: int
    loop_triggered: bool; n_loop_iterations: int
    loop_history: List[LoopIteration] = field(default_factory=list)
    stop_reason: str = "initial_pass"; latency_ms: float = 0.0


class QueryExpander:
    def __init__(self, model, tokenizer, device, expansion_prompt, max_new_tokens=80):
        self.model=model; self.tokenizer=tokenizer; self.device=device
        self.prompt=expansion_prompt; self.max_new=max_new_tokens

    @torch.no_grad()
    def expand(self, query: str, iteration: int) -> str:
        full_prompt = f"{self.prompt}\n\nOriginal query: {query}\n\nRephrased query:"
        if hasattr(self.tokenizer, "apply_chat_template"):
            formatted = self.tokenizer.apply_chat_template(
                [{"role":"user","content":full_prompt}], tokenize=False, add_generation_prompt=True)
        else:
            formatted = full_prompt
        inputs = self.tokenizer(formatted, return_tensors="pt", truncation=True, max_length=256).to(self.device)
        out = self.model.generate(**inputs, max_new_tokens=self.max_new, do_sample=False,
                                   pad_token_id=self.tokenizer.eos_token_id)
        expanded = self.tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        if len(expanded.split()) < 3:
            logger.warning(f"Query expansion empty at iter={iteration}, keeping original"); return query
        logger.info(f"Expansion iter={iteration}: '{query[:50]}' → '{expanded[:50]}'")
        return expanded


class VerificationLoop:
    def __init__(self, retriever, grounding_scorer, generator, detector,
                 query_expander, r_max=3, theta_hall=0.5):
        self.retriever=retriever; self.grounding=grounding_scorer
        self.generator=generator; self.detector=detector
        self.expander=query_expander; self.r_max=r_max; self.theta=theta_hall

    def run(self, query, u_output, initial_retrieval, initial_grounding,
            initial_generation, initial_detection) -> CARVEOutput:
        t0 = time.perf_counter()
        history = [LoopIteration(r=0, query_used=query,
            p_hall=initial_detection.p_hall, answer=initial_generation.answer,
            n_docs_retrieved=len(initial_retrieval.docs),
            n_docs_filtered=len(initial_grounding.filtered_docs))]

        if not initial_detection.is_hallucinated:
            history[0].stop_reason = "p_hall_below_threshold"
            return self._out(query, history, u_output, initial_retrieval,
                             initial_grounding, False, "initial_pass_clean",
                             (time.perf_counter()-t0)*1000)

        logger.info(f"M6 | Loop triggered P_hall={initial_detection.p_hall:.4f} > {self.theta}")
        prev_p    = initial_detection.p_hall
        best_ans  = initial_generation.answer
        best_p    = initial_detection.p_hall
        best_ret  = initial_retrieval
        best_gr   = initial_grounding
        cur_q     = query
        stop      = "r_max_reached"

        for r in range(1, self.r_max + 1):
            with measure_time(f"expand_r{r}"):    cur_q = self.expander.expand(cur_q, r)
            with measure_time(f"retrieve_r{r}"):  new_ret = self.retriever.retrieve(cur_q, u_output.u_query)
            with measure_time(f"ground_r{r}"):    new_gr  = self.grounding.score_documents(cur_q, new_ret.docs, u_output.u_query)
            with measure_time(f"generate_r{r}"):  new_gen = self.generator.generate(cur_q, new_gr.filtered_docs, u_output.routing_tier)
            with measure_time(f"detect_r{r}"):    new_det = self.detector.predict(cur_q, new_gen.answer, new_gr.filtered_docs)

            if new_det.p_hall < best_p:
                best_p=new_det.p_hall; best_ans=new_gen.answer; best_gr=new_gr; best_ret=new_ret

            rec = LoopIteration(r=r, query_used=cur_q, p_hall=new_det.p_hall,
                                answer=new_gen.answer, n_docs_retrieved=len(new_ret.docs),
                                n_docs_filtered=len(new_gr.filtered_docs))
            logger.info(f"M6 r={r} P_hall={new_det.p_hall:.4f} prev={prev_p:.4f}")

            if new_det.p_hall <= self.theta:
                rec.stop_reason = "p_hall_below_threshold"; history.append(rec)
                stop = "p_hall_below_threshold"; break
            if new_det.p_hall >= prev_p:
                rec.stop_reason = "stagnation"; history.append(rec)
                stop = "stagnation"; break

            prev_p = new_det.p_hall; history.append(rec)
            if r == self.r_max: history[-1].stop_reason = "r_max_reached"

        elapsed = (time.perf_counter()-t0)*1000
        logger.info(f"M6 done | stop={stop} best_P_hall={best_p:.4f} iters={len(history)-1} lat={elapsed:.0f}ms")
        return self._out(query, history, u_output, best_ret, best_gr,
                         True, stop, elapsed, best_ans, best_p)

    def _out(self, query, history, u_output, retrieval, grounding,
             loop_triggered, stop_reason, latency_ms,
             best_answer=None, best_p_hall=None) -> CARVEOutput:
        final   = history[-1]
        answer  = best_answer or final.answer
        p_hall  = best_p_hall if best_p_hall is not None else final.p_hall
        return CARVEOutput(
            query=query, answer=answer, p_hall=p_hall,
            u_query=u_output.u_query, routing_tier=u_output.routing_tier,
            k=u_output.k, gs_weights=grounding.weights,
            n_docs_retrieved=len(retrieval.docs),
            n_docs_filtered=len(grounding.filtered_docs),
            loop_triggered=loop_triggered,
            n_loop_iterations=max(0, len(history)-1),
            loop_history=history, stop_reason=stop_reason, latency_ms=latency_ms)
