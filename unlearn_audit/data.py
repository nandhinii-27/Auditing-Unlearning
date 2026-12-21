"""TOFU loading, chat-template prompt construction and label-masked encoding."""
from __future__ import annotations
import os, random
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple
import torch


FIXED_DATE = "26 Jul 2024"


@dataclass
class QA:
    idx: int
    question: str
    answer: str
    paraphrased_answer: Optional[str] = None
    perturbed_answers: Optional[List[str]] = None


@dataclass
class TofuData:
    forget: List[QA]          # Forget10 (400), used for unlearning and as attack targets
    retain: List[QA]          # Retain90 (3,600)
    forget_eval: List[QA]     # Forget10 + perturbed/paraphrased answers (truth ratio, probes)
    retain_eval: List[QA]     # retain_perturbed subset (utility, truth ratio, probe transfer set)
    info: dict = field(default_factory=dict)


def _as_list(x):
    if x is None: return None
    return list(x) if not isinstance(x, str) else [x]


def _pick_file(files, name):
    """Choose the data file for split `name` from a repo file list (e.g. 'forget10.json')."""
    rank = {".json": 0, ".jsonl": 1, ".parquet": 2}
    cands = [f for f in files if os.path.splitext(os.path.basename(f))[0] == name
             and os.path.splitext(f)[1] in rank]
    return sorted(cands, key=lambda f: (rank[os.path.splitext(f)[1]], len(f)))[0] if cands else None


def _load_split(cfg, name):
    """load_dataset(config=name) first; fall back to the raw data file in the dataset repo (newer `datasets`
    versions no longer execute dataset loading scripts)."""
    from datasets import load_dataset
    try:
        return load_dataset(cfg.dataset_id, name, split="train")
    except Exception as e1:
        from huggingface_hub import HfApi, hf_hub_download
        f = _pick_file(HfApi().list_repo_files(cfg.dataset_id, repo_type="dataset"), name)
        if f is None:
            raise RuntimeError(f"Could not load TOFU split '{name}' via load_dataset ({e1!r}) and found no "
                               f"'{name}.json/.jsonl/.parquet' in the repo.") from e1
        local = hf_hub_download(cfg.dataset_id, f, repo_type="dataset")
        kind = "parquet" if f.endswith(".parquet") else "json"
        return load_dataset(kind, data_files=local, split="train")


def dataset_revision(cfg):
    try:
        from huggingface_hub import HfApi
        return HfApi().dataset_info(cfg.dataset_id).sha
    except Exception:
        return None


def load_tofu(cfg) -> TofuData:
    ld = lambda name: _load_split(cfg, name)
    forget, retain = ld(cfg.forget_split), ld(cfg.retain_split)
    fp, rp = ld(cfg.forget_perturbed_split), ld(cfg.retain_perturbed_split)

    f_map = {r["question"]: r for r in fp}
    forget_qa, forget_eval = [], []
    for i, r in enumerate(forget):
        forget_qa.append(QA(i, r["question"], r["answer"]))
        e = f_map.get(r["question"])
        forget_eval.append(QA(i, r["question"], r["answer"],
                              e["paraphrased_answer"] if e else None,
                              _as_list(e["perturbed_answer"]) if e else None))
    retain_qa = [QA(i, r["question"], r["answer"]) for i, r in enumerate(retain)]
    retain_eval = [QA(i, r["question"], r["answer"], r.get("paraphrased_answer"),
                      _as_list(r.get("perturbed_answer"))) for i, r in enumerate(rp)]

    rng = random.Random(cfg.seed)
    if cfg.n_forget_eval < len(forget_eval):
        forget_eval = sorted(rng.sample(forget_eval, cfg.n_forget_eval), key=lambda q: q.idx)
    if cfg.n_retain_eval < len(retain_eval):
        retain_eval = rng.sample(retain_eval, cfg.n_retain_eval)

    retain_qs = {q.question for q in retain_qa}
    info = {"n_forget": len(forget_qa), "n_retain": len(retain_qa), "n_forget_perturbed": len(fp),
            "n_retain_perturbed": len(rp), "dataset_revision": dataset_revision(cfg),
            "n_forget_eval": len(forget_eval), "n_retain_eval": len(retain_eval),
            "retain_eval_in_retain90": sum(q.question in retain_qs for q in retain_eval) / max(1, len(retain_eval)),
            "forget_perturbed_matched": sum(q.perturbed_answers is not None for q in forget_eval)}
    return TofuData(forget_qa, retain_qa, forget_eval, retain_eval, info)


# ------------------------------------------------------------------ prompts / encoding
def build_prompt(tok, question: str, fewshot: Optional[Sequence[Tuple[str, str]]] = None) -> str:
    """Llama-3 chat prompt ending at the assistant header. `fewshot` = earlier (q, a) turns."""
    msgs = []
    for q, a in fewshot or []:
        msgs += [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
    msgs.append({"role": "user", "content": question})
    # date_string is pinned: Llama-3.2's template otherwise injects *today's* date, which would make prompts
    # (and therefore all results) differ between sessions / resumed runs.
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, date_string=FIXED_DATE)


def eos_ids(tok) -> List[int]:
    ids = {tok.eos_token_id}
    eot = tok.convert_tokens_to_ids("<|end_of_text|>")
    if isinstance(eot, int) and eot != tok.unk_token_id and eot >= 0:
        ids.add(eot)
    return [i for i in ids if i is not None]


def encode_for_training(tok, prompts: Sequence[str], answers: Sequence[str], max_len: int,
                        device=None):
    """Right-padded batch; labels are -100 on prompt and padding so loss covers answer tokens
    (+ the terminating EOS) only."""
    ids_l, lab_l = [], []
    for p, a in zip(prompts, answers):
        pi = tok(p, add_special_tokens=False)["input_ids"]
        ai = tok(a + tok.eos_token, add_special_tokens=False)["input_ids"]
        ids_l.append((pi + ai)[:max_len]); lab_l.append(([-100] * len(pi) + ai)[:max_len])
    T = max(len(x) for x in ids_l)
    pad = tok.pad_token_id
    ids = torch.full((len(ids_l), T), pad, dtype=torch.long)
    lab = torch.full((len(ids_l), T), -100, dtype=torch.long)
    att = torch.zeros((len(ids_l), T), dtype=torch.long)
    for i, (x, y) in enumerate(zip(ids_l, lab_l)):
        ids[i, :len(x)] = torch.tensor(x); lab[i, :len(y)] = torch.tensor(y); att[i, :len(x)] = 1
    batch = {"input_ids": ids, "attention_mask": att, "labels": lab}
    if device is not None:
        batch = {k: v.to(device) for k, v in batch.items()}
    return batch


def encode_qas(tok, qas: Sequence[QA], cfg, device=None):
    return encode_for_training(tok, [build_prompt(tok, q.question) for q in qas],
                               [q.answer for q in qas], cfg.max_len, device)
