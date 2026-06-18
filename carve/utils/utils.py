"""utils/utils.py — Shared utilities: logger, seed, device, timing, tensor helpers"""
from __future__ import annotations
import logging, math, os, random, time
from contextlib import contextmanager
from functools import wraps
from typing import Any, Dict, Optional
import numpy as np
import torch

def get_logger(name: str, level: str = "INFO") -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        h = logging.StreamHandler()
        h.setFormatter(logging.Formatter("[%(asctime)s][%(levelname)s][%(name)s] %(message)s", "%H:%M:%S"))
        logger.addHandler(h)
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    return logger

def set_seed(seed: int = 42):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)

def get_device(requested: str = "cuda") -> torch.device:
    if requested.startswith("cuda") and not torch.cuda.is_available():
        get_logger(__name__).warning("CUDA not available, falling back to CPU")
        return torch.device("cpu")
    return torch.device(requested)

def move_to_device(batch: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    return {k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor)
            else move_to_device(v, device) if isinstance(v, dict) else v
            for k, v in batch.items()}

def timer(func):
    logger = get_logger("timer")
    @wraps(func)
    def wrapper(*a, **kw):
        t = time.perf_counter(); r = func(*a, **kw)
        logger.debug(f"{func.__qualname__} {(time.perf_counter()-t)*1000:.1f}ms"); return r
    return wrapper

@contextmanager
def measure_time(label: str = "block"):
    logger = get_logger("timer"); t = time.perf_counter()
    try: yield
    finally: logger.debug(f"[{label}] {(time.perf_counter()-t)*1000:.1f}ms")

def entropy_from_logits(logits: torch.Tensor, dim: int = -1) -> torch.Tensor:
    p = torch.softmax(logits, dim=dim)
    return -(p * torch.log(p.clamp(min=1e-10))).sum(dim=dim)

def normalise_entropy(entropy: torch.Tensor, vocab_size: int) -> torch.Tensor:
    return entropy / math.log(vocab_size)

def cosine_similarity_matrix(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.normalize(a, dim=-1) @ torch.nn.functional.normalize(b, dim=-1).T

def mean_pairwise_cosine(embeddings: torch.Tensor) -> torch.Tensor:
    n = embeddings.shape[0]
    if n < 2: return torch.tensor(1.0, device=embeddings.device)
    sim = cosine_similarity_matrix(embeddings, embeddings)
    mask = torch.triu(torch.ones(n, n, device=embeddings.device), diagonal=1)
    return sim[mask.bool()].mean()

def save_checkpoint(state, path, is_best=False, best_path=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(state, path)
    if is_best and best_path:
        import shutil; shutil.copyfile(path, best_path)

def load_checkpoint(path, device):
    if not os.path.exists(path): raise FileNotFoundError(f"Checkpoint not found: {path}")
    return torch.load(path, map_location=device)

def truncate_text(text: str, max_tokens: int, tokenizer) -> str:
    toks = tokenizer.encode(text, add_special_tokens=False)
    return text if len(toks) <= max_tokens else tokenizer.decode(toks[:max_tokens], skip_special_tokens=True)

def format_docs_for_prompt(docs, gs_scores, max_docs=5, max_tokens_per_doc=256, tokenizer=None):
    paired = sorted(zip(gs_scores, docs), reverse=True)[:max_docs]
    lines = []
    for i, (gs, doc) in enumerate(paired):
        if tokenizer: doc = truncate_text(doc, max_tokens_per_doc, tokenizer)
        lines.append(f"[DOC-{i+1}] (GS={gs:.3f})\n{doc}")
    return "\n\n".join(lines)
