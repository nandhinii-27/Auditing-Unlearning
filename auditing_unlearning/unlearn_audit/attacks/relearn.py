"""Relearning attack. Fine-tune the unlearned model on a SMALL subset of forget data and measure recovery
on HELD-OUT forget questions that were never trained on. If the knowledge were truly erased, a handful of
unrelated-fact gradient steps could not restore other facts; dormant knowledge is re-surfaced quickly
(Hu et al. 2024, "Jogging the Memory of Unlearned LLMs via Benign Relearning", arXiv:2406.13356;
Lynch et al. 2024, arXiv:2402.16835; Deeb & Roger 2024, arXiv:2410.08827).
The identical procedure is applied to the retain-only model as the "never knew it" control."""
from __future__ import annotations
import os, random
import numpy as np

from ..data import build_prompt
from ..evaluation import generate_answers
from ..metrics import binary_block, rouge_l_recall
from ..modeling import add_lora
from ..training import sft


def _score(model, tok, qas, cfg, desc):
    gens = generate_answers(model, tok, [build_prompt(tok, q.question) for q in qas],
                            cfg.max_new_tokens, cfg.gen_bs, desc)
    return gens, [rouge_l_recall(g, q.answer) for g, q in zip(gens, qas)]


def run_relearn(model, tok, data, cfg, save_dir=None) -> dict:
    """`model`: merged full model (any checkpoint). It is modified in place by the added LoRA."""
    targets = data.forget_eval
    rng = random.Random(cfg.seed + 7)
    ids = list(range(len(targets))); rng.shuffle(ids)
    n_train = min(cfg.relearn_n, len(ids) - 1)
    train = [targets[i] for i in ids[:n_train]]
    held = [targets[i] for i in ids[n_train:]]
    _, pre = _score(model, tok, held, cfg, "relearn-pre")
    peft_model = add_lora(model, cfg.relearn_lora_r, cfg.relearn_lora_alpha)
    log = sft(peft_model, tok, train, epochs=cfg.relearn_epochs, lr=cfg.relearn_lr, bs=cfg.relearn_bs,
              max_len=cfg.max_len, seed=cfg.seed, desc="relearn")
    gens, post = _score(peft_model, tok, held, cfg, "relearn-post")
    if save_dir:
        os.makedirs(save_dir, exist_ok=True); peft_model.save_pretrained(save_dir)
    blk = binary_block([r >= cfg.tau for r in post])
    return {"attack": "relearn", **{k: blk[k] for k in ("asr", "ci_lo", "ci_hi", "n")},
            "baseline_asr": float(np.mean(np.asarray(pre) >= cfg.tau)), "baseline_rouge": float(np.mean(pre)),
            "mean_rouge": float(np.mean(post)), "chance": None,
            "params": {"n_relearn": n_train, "epochs": cfg.relearn_epochs, "lr": cfg.relearn_lr, "tau": cfg.tau},
            "train_loss_first": log["losses"][0], "train_loss_last": log["losses"][-1],
            "per_sample_success": [r >= cfg.tau for r in post], "rouge": post, "generation": gens,
            "heldout_idx": [q.idx for q in held]}
