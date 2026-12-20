"""Generic fp16-AMP optimisation primitives shared by fine-tuning, unlearning and relearning."""
from __future__ import annotations
import math, os, random, time
from typing import Iterator, Sequence
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

from .data import QA, build_prompt, encode_for_training
from .utils import autocast, use_amp


def sample_nll(logits: torch.Tensor, labels: torch.Tensor):
    """Per-sample summed NLL and #answer tokens. Only answer positions are cast to fp32,
    which keeps the 128k-vocab logits affordable on a 16 GB T4. Differentiable."""
    logits, labels = logits[:, :-1], labels[:, 1:]
    mask = labels != -100
    ce = F.cross_entropy(logits[mask].float(), labels[mask], reduction="none")
    rows = torch.arange(labels.size(0), device=labels.device)[:, None].expand_as(labels)[mask]
    s = torch.zeros(labels.size(0), device=labels.device, dtype=torch.float32).index_add(0, rows, ce)
    return s, mask.sum(1).clamp(min=1)


class AmpStepper:
    """AdamW + linear warm-up/decay + GradScaler (fp16) + grad clipping."""

    def __init__(self, params, lr, total_steps, warmup_frac=0.1, max_norm=1.0, weight_decay=0.0):
        self.params = [p for p in params if p.requires_grad]
        self.opt = torch.optim.AdamW(self.params, lr=lr, weight_decay=weight_decay)
        warm = max(1, int(total_steps * warmup_frac))
        lam = lambda s: (s + 1) / warm if s < warm else max(1e-3, (total_steps - s) / max(1, total_steps - warm))
        self.sched = torch.optim.lr_scheduler.LambdaLR(self.opt, lam)
        self.scaler = torch.amp.GradScaler("cuda", enabled=use_amp())
        self.max_norm = max_norm

    def step(self, loss: torch.Tensor) -> float:
        self.opt.zero_grad(set_to_none=True)
        self.scaler.scale(loss).backward()
        self.scaler.unscale_(self.opt)
        gn = torch.nn.utils.clip_grad_norm_(self.params, self.max_norm)
        self.scaler.step(self.opt); self.scaler.update(); self.sched.step()
        return float(gn)


    def state_dict(self):
        return {"opt": self.opt.state_dict(), "sched": self.sched.state_dict(), "scaler": self.scaler.state_dict()}

    def load_state_dict(self, d):
        self.opt.load_state_dict(d["opt"]); self.sched.load_state_dict(d["sched"]); self.scaler.load_state_dict(d["scaler"])


def epoch_batches(items: Sequence, bs: int, epochs: int, seed: int) -> Iterator[list]:
    rng = random.Random(seed)
    for _ in range(epochs):
        order = list(range(len(items))); rng.shuffle(order)
        for i in range(0, len(order), bs):
            yield [items[j] for j in order[i:i + bs]]


def n_steps(n_items: int, bs: int, epochs: int) -> int:
    return epochs * math.ceil(n_items / bs)


def encode_batch(tok, qas: Sequence[QA], max_len: int, device):
    return encode_for_training(tok, [build_prompt(tok, q.question) for q in qas],
                               [q.answer for q in qas], max_len, device)


def forward_logits(model, batch):
    with autocast():
        return model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits


def _save_resume(path, model, stepper, step, losses, elapsed, tag):
    state = {"step": step, "losses": losses, "elapsed": elapsed, "tag": tag, "stepper": stepper.state_dict(),
             "trainable": {n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad}}
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(state, path + ".tmp"); os.replace(path + ".tmp", path)      # atomic: never a half-written file


def sft(model, tok, examples: Sequence[QA], *, epochs, lr, bs, max_len, seed, warmup=0.1,
        max_norm=1.0, desc="sft", log_every=25, resume_path=None, resume_every=250, resume_tag="",
        _stop_after=None) -> dict:
    """Supervised fine-tuning (token-mean NLL on answer tokens). If `resume_path` is given, the trainable
    weights + optimiser/scheduler/scaler state are saved every `resume_every` steps and training continues
    from them after an interruption (batch order is a deterministic function of `seed`, so a resumed run
    follows the same trajectory). `_stop_after` simulates an interruption (tests only)."""
    dev = next(model.parameters()).device
    total = n_steps(len(examples), bs, epochs)
    stepper = AmpStepper(model.parameters(), lr, total, warmup, max_norm)
    losses, start, prior = [], 0, 0.0
    if resume_path and os.path.exists(resume_path):
        st = torch.load(resume_path, map_location="cpu", weights_only=False)
        if st.get("tag") == resume_tag and st["step"] < total:
            params = dict(model.named_parameters())
            for n, v in st["trainable"].items():
                params[n].data.copy_(v.to(params[n].device, params[n].dtype))
            stepper.load_state_dict(st["stepper"])
            start, losses, prior = st["step"], list(st["losses"]), st["elapsed"]
            print(f"[resume] {desc}: continuing from step {start}/{total}")
        else:
            print(f"[resume] {desc}: ignoring stale resume file (different settings or already finished)")
    model.train(); t0 = time.perf_counter()
    bar = tqdm(epoch_batches(examples, bs, epochs, seed), total=total, desc=desc, initial=start)
    for step, qas in enumerate(bar):
        if step < start:
            continue
        if _stop_after is not None and step >= _stop_after:
            raise KeyboardInterrupt("simulated interruption")
        batch = encode_batch(tok, qas, max_len, dev)
        s, n = sample_nll(forward_logits(model, batch), batch["labels"])
        loss = s.sum() / n.sum()
        stepper.step(loss)
        losses.append(float(loss.detach()))
        if step % log_every == 0:
            bar.set_postfix(loss=f"{losses[-1]:.4f}")
        if resume_path and (step + 1) % resume_every == 0 and step + 1 < total:
            _save_resume(resume_path, model, stepper, step + 1, losses, prior + time.perf_counter() - t0, resume_tag)
    model.eval()
    if resume_path and os.path.exists(resume_path):
        os.remove(resume_path)
    return {"losses": losses, "steps": total, "resumed_from": start, "prior_seconds": prior}
