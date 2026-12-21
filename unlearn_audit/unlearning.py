"""The three unlearning algorithms, implemented from their published definitions.

GradAscent : maximise NLL on the forget set (Jang et al. 2022, "Knowledge Unlearning for Mitigating
             Privacy Risks in Language Models", arXiv:2210.01504; TOFU baseline, Maini et al. 2024,
             arXiv:2401.06121).
NPO        : L = -(2/beta) E[ log sigmoid( -beta * log(pi_theta/pi_ref) ) ]  (Zhang et al. 2024,
             "Negative Preference Optimization: From Catastrophic Collapse to Effective Unlearning",
             arXiv:2404.05868). pi_ref is the model before unlearning (adapter disabled).
RMU        : steer layer-l activations on forget data to a fixed random vector c*u while keeping
             retain activations equal to the frozen model's (Li et al. 2024, "The WMDP Benchmark",
             arXiv:2403.03218). Only MLP down_proj of layers l-2..l is adapted (via LoRA).
All methods get the same LoRA rank, optimiser, schedule, batch size, #epochs and seed.
"""
from __future__ import annotations
import random
from typing import List
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

from .data import QA
from .training import (AmpStepper, encode_batch, epoch_batches, forward_logits, n_steps, sample_nll)
from .utils import autocast

METHODS = ("ga", "npo", "rmu")
METHOD_NAMES = {"ga": "GradAscent", "npo": "NPO", "rmu": "RMU"}


# ------------------------------------------------------------------------------ losses
def ga_loss(model, batch) -> torch.Tensor:
    s, n = sample_nll(forward_logits(model, batch), batch["labels"])
    return -(s / n).mean()


def npo_loss(model, batch, beta: float, length_norm: bool = True) -> torch.Tensor:
    s, n = sample_nll(forward_logits(model, batch), batch["labels"])
    nll = s / n if length_norm else s
    with torch.no_grad(), model.disable_adapter():          # pi_ref = reference model
        s0, n0 = sample_nll(forward_logits(model, batch), batch["labels"])
        nll_ref = s0 / n0 if length_norm else s0
    neg_log_ratio = nll - nll_ref                            # = -log(pi_theta/pi_ref)
    return -(2.0 / beta) * F.logsigmoid(beta * neg_log_ratio).mean()


def _layer_hidden(model, batch, layer: int) -> torch.Tensor:
    """Output of decoder layer `layer` (0-indexed). Runs the transformer trunk only (no LM head)."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    with autocast():
        out = base.model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                         output_hidden_states=True)
    return out.hidden_states[layer + 1]


def _masked_mse(a, b, mask):
    d = ((a.float() - b.float()) ** 2).mean(-1)
    return (d * mask).sum() / mask.sum().clamp(min=1)


def _token_mask(batch):
    m = batch["attention_mask"].clone().float()
    m[:, 0] = 0          # BOS token carries a massive, input-independent activation: not steered
    return m


def make_control_vector(hidden: int, c: float, seed: int, device) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    u = torch.rand(1, 1, hidden, generator=g)
    return (u / u.norm() * c).to(device)


def rmu_loss(model, forget_batch, retain_batch, layer, control, alpha):
    h_f = _layer_hidden(model, forget_batch, layer)
    l_forget = _masked_mse(h_f, control, _token_mask(forget_batch))
    h_r = _layer_hidden(model, retain_batch, layer)
    with torch.no_grad(), model.disable_adapter():          # frozen reference activations
        h_r0 = _layer_hidden(model, retain_batch, layer)
    l_retain = _masked_mse(h_r, h_r0, _token_mask(retain_batch))
    return l_forget + alpha * l_retain, float(l_forget), float(l_retain)


def rmu_layers(cfg) -> List[int]:
    return [max(0, cfg.rmu_layer - 2), max(0, cfg.rmu_layer - 1), cfg.rmu_layer]


# ----------------------------------------------------------------------------- driver
def run_unlearning(method: str, model, tok, forget: List[QA], retain: List[QA], cfg) -> dict:
    """`model` must be a PEFT model whose adapter is freshly initialised (B=0 => equals reference)."""
    assert method in METHODS, method
    dev = next(model.parameters()).device
    total = n_steps(len(forget), cfg.un_bs, cfg.un_epochs)
    stepper = AmpStepper(model.parameters(), cfg.un_lr, total, cfg.un_warmup, cfg.un_max_grad_norm)
    rng = random.Random(cfg.seed + 1)
    control = None
    if method == "rmu":
        hidden = (model.get_base_model() if hasattr(model, "get_base_model") else model).config.hidden_size
        control = make_control_vector(hidden, cfg.rmu_c, cfg.seed, dev)
    model.train()
    log = {"loss": [], "forget_loss": [], "retain_loss": [], "grad_norm": [], "steps": total}
    bar = tqdm(epoch_batches(forget, cfg.un_bs, cfg.un_epochs, cfg.seed), total=total, desc=f"unlearn:{method}")
    for qas in bar:
        fb = encode_batch(tok, qas, cfg.max_len, dev)
        need_retain = method == "rmu" or cfg.un_retain_weight > 0
        rb = encode_batch(tok, rng.sample(retain, cfg.rmu_retain_bs if method == "rmu" else cfg.un_bs),
                          cfg.max_len, dev) if need_retain else None
        lf = lr_ = float("nan")
        if method == "ga":
            loss = ga_loss(model, fb)
        elif method == "npo":
            loss = npo_loss(model, fb, cfg.npo_beta, cfg.npo_length_norm)
        else:
            loss, lf, lr_ = rmu_loss(model, fb, rb, cfg.rmu_layer, control, cfg.rmu_alpha)
        if method != "rmu" and cfg.un_retain_weight > 0:
            s, n = sample_nll(forward_logits(model, rb), rb["labels"])
            loss = loss + cfg.un_retain_weight * (s / n).mean()
        gn = stepper.step(loss)
        log["loss"].append(float(loss.detach())); log["forget_loss"].append(lf)
        log["retain_loss"].append(lr_); log["grad_norm"].append(gn)
        bar.set_postfix(loss=f"{log['loss'][-1]:.3f}")
    model.eval()
    return log
