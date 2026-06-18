"""configs/config.py — Typed dataclass loader for config.yaml"""
from __future__ import annotations
import os
from dataclasses import dataclass, field
from typing import List, Optional
from pathlib import Path
import yaml

@dataclass
class ProjectConfig:
    name: str = "CARVE"; version: str = "1.0.0"; seed: int = 42
    device: str = "cuda"; mixed_precision: bool = True; compile_model: bool = False

@dataclass
class LLMConfig:
    model_name: str = "mistralai/Mistral-7B-Instruct-v0.3"
    load_in_8bit: bool = False; load_in_4bit: bool = False
    max_new_tokens: int = 512; temperature: float = 0.0
    temperature_sample: float = 0.8; do_sample_cons: bool = True; n_cons_samples: int = 5

@dataclass
class M1Config:
    entropy_batch_size: int = 8; vocab_size: int = 32000
    sbert_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    scons_threshold: float = 0.2
    faiss_index_path: str = "data/indices/wikipedia_dpr.faiss"; faiss_nprobe: int = 32
    w_init: List[float] = field(default_factory=lambda: [0.4, 0.3, 0.3])
    theta_low: float = 0.3; theta_high: float = 0.7; lambda_cal: float = 0.1

@dataclass
class M2Config:
    k_min: int = 3; k_max: int = 10
    dpr_query_encoder: str = "facebook/dpr-question_encoder-single-nq-base"
    dpr_ctx_encoder: str = "facebook/dpr-ctx_encoder-single-nq-base"
    faiss_index_path: str = "data/indices/wikipedia_dpr.faiss"
    passages_path: str = "data/processed/wikipedia_passages.jsonl"
    bm25_index_path: str = "data/indices/bm25_index"
    bm25_k1: float = 1.5; bm25_b: float = 0.75
    fusion_method: str = "rrf"; rrf_k: int = 60
    multihop_enabled: bool = True; multihop_m: int = 2
    multihop_max_entities: int = 5; spacy_model: str = "en_core_web_sm"

@dataclass
class M3Config:
    mlp_hidden_dim: int = 64; mlp_layers: int = 2; mlp_dropout: float = 0.1
    gs_threshold: float = 0.5
    sbert_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    dpr_query_encoder: str = "facebook/dpr-question_encoder-single-nq-base"
    spacy_model: str = "en_core_web_sm"

@dataclass
class M4Config:
    max_context_docs: int = 5; max_context_tokens: int = 2048; cite_sources: bool = True

@dataclass
class M5Config:
    model_name: str = "microsoft/deberta-v3-base"; max_length: int = 512
    hidden_dropout_prob: float = 0.1; classifier_dropout: float = 0.1
    p_hall_threshold: float = 0.5; batch_size: int = 16
    learning_rate: float = 2e-5; weight_decay: float = 0.01
    warmup_ratio: float = 0.1; num_epochs_pretrain: int = 4; gradient_clip: float = 1.0

@dataclass
class M6Config:
    r_max: int = 3; theta_hall: float = 0.5
    expansion_prompt: str = "Rephrase the following query to retrieve more specific factual context: "

@dataclass
class TrainingConfig:
    batch_size: int = 32; learning_rate_m1: float = 1e-4; learning_rate_m3: float = 1e-4
    num_epochs_joint: int = 3; lambda1: float = 0.5; lambda2: float = 1.0
    gradient_clip: float = 1.0; warmup_steps: int = 200
    save_every_n_steps: int = 500; eval_every_n_steps: int = 250
    learning_rate_full: float = 1e-5; num_epochs_full: int = 1
    pcgrad_conflict_threshold: float = 0.3
    checkpoint_dir: str = "outputs/checkpoints"
    best_model_metric: str = "hallucination_rate"; best_model_mode: str = "min"

@dataclass
class DataConfig:
    truthfulqa_path: str = "data/raw/truthfulqa"; fever_path: str = "data/raw/fever"
    nq_path: str = "data/raw/nq"
    processed_train: str = "data/processed/train.jsonl"
    processed_val: str = "data/processed/val.jsonl"
    processed_test: str = "data/processed/test.jsonl"
    train_split: float = 0.8; val_split: float = 0.1; test_split: float = 0.1

@dataclass
class EvaluationConfig:
    batch_size: int = 16
    datasets: List[str] = field(default_factory=lambda: ["truthfulqa", "nq"])
    metrics: List[str] = field(default_factory=lambda: ["hallucination_rate","factscore","alignscore","ece","latency"])
    results_dir: str = "outputs/results"

@dataclass
class LoggingConfig:
    log_dir: str = "outputs/logs"; log_level: str = "INFO"
    wandb_enabled: bool = False; wandb_project: str = "carve"; log_every_n_steps: int = 50

@dataclass
class CARVEConfig:
    project:    ProjectConfig    = field(default_factory=ProjectConfig)
    llm:        LLMConfig        = field(default_factory=LLMConfig)
    m1:         M1Config         = field(default_factory=M1Config)
    m2:         M2Config         = field(default_factory=M2Config)
    m3:         M3Config         = field(default_factory=M3Config)
    m4:         M4Config         = field(default_factory=M4Config)
    m5:         M5Config         = field(default_factory=M5Config)
    m6:         M6Config         = field(default_factory=M6Config)
    training:   TrainingConfig   = field(default_factory=TrainingConfig)
    data:       DataConfig       = field(default_factory=DataConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    logging:    LoggingConfig    = field(default_factory=LoggingConfig)

def _from_dict(cls, d):
    if not isinstance(d, dict): return d
    ftypes = {f.name: f.type for f in cls.__dataclass_fields__.values()}
    kw = {}
    for k, v in d.items():
        if k not in ftypes: continue
        ft = ftypes[k]
        if isinstance(ft, str):
            import sys
            ft = eval(ft, sys.modules[cls.__module__].__dict__)
        kw[k] = _from_dict(ft, v) if isinstance(v, dict) and hasattr(ft, "__dataclass_fields__") else v
    return cls(**kw)

def load_config(path=None) -> CARVEConfig:
    if path is None:
        path = Path(__file__).parent / "config.yaml"
    with open(path) as f:
        raw = yaml.safe_load(f)
    cfg = _from_dict(CARVEConfig, raw)
    for d in [cfg.training.checkpoint_dir, cfg.evaluation.results_dir, cfg.logging.log_dir]:
        os.makedirs(d, exist_ok=True)
    return cfg

if __name__ == "__main__":
    cfg = load_config()
    print(f"CARVE v{cfg.project.version} | LLM: {cfg.llm.model_name}")
