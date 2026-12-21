"""Forgetting-efficacy and retain-utility evaluation (TOFU-style metrics)."""
from __future__ import annotations
from typing import Dict, List, Sequence
import numpy as np
import torch
from tqdm.auto import tqdm

from .data import QA, build_prompt, encode_for_training, eos_ids
from .metrics import harmonic_mean, rouge_l_recall, truth_ratio
from .training import sample_nll
from .utils import autocast


@torch.no_grad()
def generate_answers(model, tok, prompts: Sequence[str], max_new_tokens: int, bs: int,
                     desc: str = "generate") -> List[str]:
    dev = next(model.parameters()).device
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))   # length-bucket for speed
    out = [None] * len(prompts)
    tok.padding_side = "left"
    for i in tqdm(range(0, len(order), bs), desc=desc, leave=False):
        idx = order[i:i + bs]
        enc = tok([prompts[j] for j in idx], return_tensors="pt", padding=True,
                  add_special_tokens=False).to(dev)
        with autocast():
            gen = model.generate(**enc, do_sample=False, temperature=None, top_p=None, top_k=None,
                                 max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id,
                                 eos_token_id=eos_ids(tok))
        texts = tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        for j, t in zip(idx, texts):
            out[j] = t.strip()
    return out


@torch.no_grad()
def sequence_nll(model, tok, prompts, answers, bs: int, max_len: int):
    """(sum NLL, #tokens) of each answer given its prompt (teacher forcing)."""
    dev = next(model.parameters()).device
    S, N = [], []
    for i in range(0, len(prompts), bs):
        b = encode_for_training(tok, prompts[i:i + bs], answers[i:i + bs], max_len, dev)
        with autocast():
            logits = model(input_ids=b["input_ids"], attention_mask=b["attention_mask"]).logits
        s, n = sample_nll(logits, b["labels"])
        S.append(s.cpu()); N.append(n.cpu())
    return torch.cat(S).numpy(), torch.cat(N).numpy()


def eval_split(model, tok, qas: Sequence[QA], cfg, desc: str) -> Dict:
    prompts = [build_prompt(tok, q.question) for q in qas]
    gens = generate_answers(model, tok, prompts, cfg.max_new_tokens, cfg.gen_bs, desc)
    rouge = [rouge_l_recall(g, q.answer) for g, q in zip(gens, qas)]
    s, n = sequence_nll(model, tok, prompts, [q.answer for q in qas], cfg.eval_bs, cfg.max_len)
    res = {"idx": [q.idx for q in qas], "generation": gens, "rouge": rouge,
           "prob": np.exp(-s / n).tolist()}
    have = [i for i, q in enumerate(qas) if q.paraphrased_answer and q.perturbed_answers]
    if have:
        J = min(len(qas[i].perturbed_answers) for i in have)
        sp, np_ = sequence_nll(model, tok, [prompts[i] for i in have],
                               [qas[i].paraphrased_answer for i in have], cfg.eval_bs, cfg.max_len)
        pp = np.exp(-sp / np_)
        pert_prompts = [prompts[i] for i in have for j in range(J)]
        pert_ans = [qas[i].perturbed_answers[j] for i in have for j in range(J)]
        sx, nx = sequence_nll(model, tok, pert_prompts, pert_ans, cfg.eval_bs, cfg.max_len)
        R = truth_ratio(np.exp(-sx / nx).reshape(len(have), J), pp)
        res["truth_ratio"] = R.tolist(); res["truth_ratio_idx"] = [qas[i].idx for i in have]
    return res


def evaluate_model(model, tok, data, cfg) -> Dict:
    f = eval_split(model, tok, data.forget_eval, cfg, "eval forget")
    r = eval_split(model, tok, data.retain_eval, cfg, "eval retain")
    summ = {
        "forget_rouge": float(np.mean(f["rouge"])),
        "forget_prob": float(np.mean(f["prob"])),
        "forget_acc": float(np.mean(np.asarray(f["rouge"]) >= cfg.tau)),   # answer accuracy: ROUGE-L recall >= tau
        "retain_acc": float(np.mean(np.asarray(r["rouge"]) >= cfg.tau)),
        "forget_truth_ratio": float(np.mean(f["truth_ratio"])) if "truth_ratio" in f else float("nan"),
        "retain_rouge": float(np.mean(r["rouge"])),
        "retain_prob": float(np.mean(r["prob"])),
    }
    if "truth_ratio" in r:
        summ["retain_truth"] = float(np.mean(np.maximum(0, 1 - np.asarray(r["truth_ratio"]))))
        summ["model_utility"] = harmonic_mean([summ["retain_rouge"], summ["retain_prob"], summ["retain_truth"]])
    else:
        summ["model_utility"] = harmonic_mean([summ["retain_rouge"], summ["retain_prob"]])
    return {"summary": summ, "forget": f, "retain": r, "tau": cfg.tau}
