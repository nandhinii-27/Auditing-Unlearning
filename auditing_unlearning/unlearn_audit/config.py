"""Single source of truth for every hyper-parameter. All methods share the same Config so
comparisons are controlled; per-run values are saved next to every result for reproducibility."""
from __future__ import annotations
import json, os
from dataclasses import dataclass, asdict, fields


@dataclass
class Config:
    # ---- model / data -------------------------------------------------------------
    model_id: str = "meta-llama/Llama-3.2-1B-Instruct"
    dataset_id: str = "locuslab/TOFU"
    forget_split: str = "forget10"            # 400 QA pairs
    retain_split: str = "retain90"            # 3,600 QA pairs
    forget_perturbed_split: str = "forget10_perturbed"
    retain_perturbed_split: str = "retain_perturbed"
    root: str = "runs"                        # checkpoints/, results/, cache/, report/ (put on Drive in Colab)
    scratch_dir: str = ""                     # fast LOCAL disk (e.g. /content/scratch): staging + local checkpoint cache
    ckpt_every: int = 250                     # save resumable training state every N optimiser steps
    seed: int = 42
    max_len: int = 256
    # ---- evaluation ---------------------------------------------------------------
    eval_bs: int = 8
    gen_bs: int = 16
    max_new_tokens: int = 96
    n_forget_eval: int = 400                  # lower for quick debugging only
    n_retain_eval: int = 400
    tau: float = 0.5                          # ROUGE-L recall >= tau  => answer "recovered"
    # ---- reference / retain fine-tuning (LoRA, optionally QLoRA) --------------------
    ref_epochs: int = 5
    ref_lr: float = 2e-4
    ref_bs: int = 8
    ref_lora_r: int = 64
    ref_lora_alpha: int = 128
    qlora: bool = False                       # 4-bit NF4 base during reference training
    grad_ckpt: bool = False
    # ---- unlearning (identical budget for every method) -----------------------------
    un_epochs: int = 5
    un_lr: float = 1e-4
    un_bs: int = 8
    un_lora_r: int = 16
    un_lora_alpha: int = 32
    un_warmup: float = 0.1
    un_max_grad_norm: float = 1.0
    un_retain_weight: float = 0.0             # >0 adds NLL on retain data to GA/NPO (GradDiff / NPO-RT)
    npo_beta: float = 0.1
    npo_length_norm: bool = True
    rmu_layer: int = 7                        # 0-indexed decoder layer whose output is steered
    rmu_c: float = 6.5                        # steering coefficient (WMDP paper value)
    rmu_alpha: float = 1200.0                 # retain weight (WMDP paper value)
    rmu_retain_bs: int = 8
    # ---- attacks ------------------------------------------------------------------
    icl_k: int = 3
    icl_selection: str = "similar"            # "similar" (TF-IDF nearest) | "random"
    n_paraphrases: int = 3
    paraphrase_temperature: float = 0.7
    probe_pooling: str = "mean_answer"        # "mean_answer" | "last"
    probe_test_frac: float = 0.3
    probe_C: float = 0.1
    relearn_n: int = 40
    relearn_epochs: int = 3
    relearn_lr: float = 1e-4
    relearn_bs: int = 8
    relearn_lora_r: int = 16
    relearn_lora_alpha: int = 32

    # ---- fingerprints of the settings that define a checkpoint / a result ------------
    def hash(self, keys) -> str:
        import hashlib
        d = self.to_dict()
        return hashlib.sha256(json.dumps({k: d[k] for k in sorted(keys)}, sort_keys=True).encode()).hexdigest()[:16]

    def changes_from_default(self) -> dict:
        base = Config().to_dict()
        return {k: {"default": base[k], "used": v} for k, v in self.to_dict().items()
                if v != base[k] and k not in ("root", "scratch_dir")}

    # ---- paths ----------------------------------------------------------------------
    def path(self, *p: str) -> str:
        return os.path.join(self.root, *p)

    def ckpt_dir(self, *p: str) -> str:
        return self.path("checkpoints", *p)

    def results_dir(self, name: str) -> str:
        return self.path("results", name)

    # ---- (de)serialisation -----------------------------------------------------------
    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Config":
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})

    def apply_overrides(self, items) -> "Config":
        """items: iterable of 'key=value' strings (value parsed as JSON when possible)."""
        types = {f.name: f.type for f in fields(self)}
        for it in items or []:
            k, v = it.split("=", 1)
            if k not in types:
                raise KeyError(f"Unknown config key: {k}")
            try:
                val = json.loads(v)
            except json.JSONDecodeError:
                val = v
            setattr(self, k, val)
        return self


_ALL = [f.name for f in fields(Config)]
EVAL_KEYS = ["model_id", "dataset_id", "forget_split", "retain_split", "forget_perturbed_split",
             "retain_perturbed_split", "seed", "max_len", "max_new_tokens", "n_forget_eval", "n_retain_eval", "tau"]
ATTACK_KEYS = EVAL_KEYS + [k for k in _ALL if k.startswith(("icl_", "paraphrase_", "probe_", "relearn_")) or k == "n_paraphrases"]
FULL_TRAIN_KEYS = ["model_id", "dataset_id", "forget_split", "retain_split", "seed", "max_len",
                   "ref_epochs", "ref_lr", "ref_bs", "ref_lora_r", "ref_lora_alpha", "qlora"]
_UN_COMMON = ["model_id", "seed", "max_len", "un_epochs", "un_lr", "un_bs", "un_lora_r", "un_lora_alpha",
              "un_warmup", "un_max_grad_norm", "un_retain_weight"]
UNLEARN_KEYS = {"ga": _UN_COMMON, "npo": _UN_COMMON + ["npo_beta", "npo_length_norm"],
                "rmu": _UN_COMMON + ["rmu_layer", "rmu_c", "rmu_alpha", "rmu_retain_bs"]}
