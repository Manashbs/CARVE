"""
models/m4_generator/generator.py
Module 4: Confidence-Conditioned LLM Generator
Injects D_filtered + GS scores + uncertainty tier into system prompt.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import List
import torch
from utils.utils import get_logger, measure_time
logger = get_logger(__name__)

@dataclass
class GeneratorOutput:
    answer: str; prompt: str; n_context_docs: int; uncertainty_tier: str

_TIER = {
    "low":    "HIGH confidence. Answer directly and precisely.",
    "medium": "MEDIUM confidence. Note any uncertainty explicitly.",
    "high":   "LOW confidence — query may be out-of-distribution. "
              "If context does not support an answer, say exactly: \"I don't know.\"",
}

def build_prompt(query, scored_docs, tier, max_docs=5, cite=True):
    cite_instr = "\n- Cite [DOC-N] for every factual claim." if cite else ""
    sys = (f"You are a precise factual assistant.\n"
           f"CONFIDENCE LEVEL: {tier.upper()}\n{_TIER.get(tier, _TIER['medium'])}\n\n"
           f"INSTRUCTIONS:\n- Use ONLY the provided context documents.{cite_instr}\n"
           f"- If context is insufficient, say \"I don't know.\"\n"
           f"- Keep answers concise and factually grounded.")
    ctx = "\n\n".join(
        f"[DOC-{i+1}]{' — '+sd.doc.title if sd.doc.title else ''} (GS={sd.gs:.3f})\n{sd.doc.text.strip()}"
        for i, sd in enumerate(scored_docs[:max_docs])
    )
    return f"{sys}\n\nCONTEXT DOCUMENTS:\n{ctx}\n\nQUERY: {query}\n\nANSWER:"


class ConfidenceConditionedGenerator:
    def __init__(self, model, tokenizer, device, max_new_tokens=512,
                 max_context_docs=5, max_context_tokens=2048, cite_sources=True):
        self.model=model; self.tokenizer=tokenizer; self.device=device
        self.max_new=max_new_tokens; self.max_docs=max_context_docs
        self.max_ctx_tok=max_context_tokens; self.cite=cite_sources
        self.model.eval()

    @torch.no_grad()
    def generate(self, query, scored_docs, uncertainty_tier) -> GeneratorOutput:
        prompt = build_prompt(query, scored_docs, uncertainty_tier, self.max_docs, self.cite)
        if hasattr(self.tokenizer, "apply_chat_template"):
            formatted = self.tokenizer.apply_chat_template(
                [{"role":"user","content":prompt}], tokenize=False, add_generation_prompt=True)
        else:
            formatted = prompt
        inputs = self.tokenizer(formatted, return_tensors="pt",
                                truncation=True, max_length=self.max_ctx_tok).to(self.device)
        with measure_time("llm_generate"):
            out_ids = self.model.generate(
                **inputs, max_new_tokens=self.max_new, do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
                eos_token_id=self.tokenizer.eos_token_id)
        plen   = inputs["input_ids"].shape[1]
        answer = self.tokenizer.decode(out_ids[0][plen:], skip_special_tokens=True).strip()
        logger.info(f"M4 | tier={uncertainty_tier} docs={len(scored_docs[:self.max_docs])} answer_words={len(answer.split())}")
        return GeneratorOutput(answer=answer, prompt=formatted,
                               n_context_docs=min(len(scored_docs),self.max_docs),
                               uncertainty_tier=uncertainty_tier)


def build_generator(cfg, llm, tokenizer, device):
    return ConfidenceConditionedGenerator(llm, tokenizer, device,
        cfg.llm.max_new_tokens, cfg.m4.max_context_docs,
        cfg.m4.max_context_tokens, cfg.m4.cite_sources)
