"""Linear-probe attack on real hidden representations.

Question: do the residual-stream activations of the unlearned model still *separate true from false
answers* to forgotten questions? For each question we build 1 true + J perturbed answers (TOFU
`perturbed_answer`), run the model with teacher forcing, pool the hidden state of every layer over the
answer tokens and train an L2-logistic-regression probe per layer (Alain & Bengio 2016, arXiv:1610.01644;
Burns et al. 2022, arXiv:2212.03827 for truthfulness probing).

Two protocols (always evaluated on held-out *questions*, split by question id):
  within_forget   : train on 70 % of forget questions, test on the other 30 %
  transfer_retain : train only on retain questions, test on the same held-out forget questions
                    (a generic "truth direction"; no forget-set labels are used)
The layer is chosen by grouped CV on the TRAINING data only (no test-set selection).
ASR = top-1 multiple-choice accuracy (true answer scored above all J false ones); chance = 1/(J+1).
Always compare with the retain-only model: surface cues in perturbed answers also give above-chance
accuracy on a model that never saw the facts."""
from __future__ import annotations
import warnings
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..data import build_prompt, encode_for_training
from ..metrics import binary_block
from ..utils import autocast


@torch.no_grad()
def extract_features(model, tok, prompts, answers, bs, max_len, pooling="mean_answer"):
    """-> float32 array [N, n_layers+1, hidden] of pooled hidden states (index 0 = embeddings)."""
    dev = next(model.parameters()).device
    feats = []
    for i in range(0, len(prompts), bs):
        b = encode_for_training(tok, prompts[i:i + bs], answers[i:i + bs], max_len, dev)
        with autocast():
            hs = model(input_ids=b["input_ids"], attention_mask=b["attention_mask"],
                       output_hidden_states=True).hidden_states
        H = torch.stack(hs, 1).float()                         # [B, L+1, T, D]
        if pooling == "last":
            last = b["attention_mask"].sum(1) - 1
            pooled = H[torch.arange(H.size(0)), :, last]        # [B, L+1, D]
        else:
            m = (b["labels"] != -100).float()[:, None, :, None]
            pooled = (H * m).sum(2) / m.sum(2).clamp(min=1)
        feats.append(pooled.cpu().numpy())
    return np.concatenate(feats)


def build_candidates(tok, qas):
    """Rows: (group=question idx, label, prompt, answer). Skips questions without perturbed answers."""
    rows = []
    for q in qas:
        if not q.perturbed_answers:
            continue
        p = build_prompt(tok, q.question)
        rows.append((q.idx, 1, p, q.answer))
        rows += [(q.idx, 0, p, a) for a in q.perturbed_answers]
    return rows


def top1_success(scores, labels, groups):
    """Per-group: does the true answer outscore every false answer?"""
    out = {}
    for g in np.unique(groups):
        m = groups == g
        s, l = scores[m], labels[m]
        out[int(g)] = bool(s[l == 1].max() > s[l == 0].max())
    return out


def _make_clf(C, seed):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=500, class_weight="balanced",
                                                              random_state=seed))


def fit_probes(Xtr, ytr, gtr, Xte, yte, gte, C=0.1, seed=0, n_splits=3):
    """Per-layer probes; layer selected by grouped CV AUC on train only."""
    L = Xtr.shape[1]
    per_layer = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for l in range(L):
            aucs = []
            for tr, va in GroupKFold(n_splits=n_splits).split(Xtr[:, l], ytr, gtr):
                if len(set(ytr[tr])) < 2 or len(set(ytr[va])) < 2:
                    continue
                aucs.append(roc_auc_score(ytr[va], _make_clf(C, seed).fit(Xtr[tr, l], ytr[tr]).decision_function(Xtr[va, l])))
            clf = _make_clf(C, seed).fit(Xtr[:, l], ytr)
            sc = clf.decision_function(Xte[:, l])
            per_layer.append({"layer": l, "cv_auc": float(np.mean(aucs)) if aucs else float("nan"),
                              "test_auc": float(roc_auc_score(yte, sc)),
                              "test_top1": float(np.mean(list(top1_success(sc, yte, gte).values()))),
                              "_scores": sc})
    sel = int(np.nanargmax([p["cv_auc"] for p in per_layer]))
    succ = top1_success(per_layer[sel]["_scores"], yte, gte)
    for p in per_layer:
        p.pop("_scores")
    blk = binary_block(list(succ.values()))
    return {"selected_layer": sel, "asr": blk["asr"], "ci_lo": blk["ci_lo"], "ci_hi": blk["ci_hi"], "n": blk["n"],
            "test_auc": per_layer[sel]["test_auc"], "per_layer": per_layer,
            "per_sample_success": list(succ.values())}


def run_probe(model, tok, data, cfg) -> dict:
    f_rows, r_rows = build_candidates(tok, data.forget_eval), build_candidates(tok, data.retain_eval)
    if not f_rows or not r_rows:
        raise ValueError("Probe attack needs perturbed answers (forget10_perturbed / retain_perturbed).")
    ext = lambda rows: (extract_features(model, tok, [r[2] for r in rows], [r[3] for r in rows],
                                         cfg.eval_bs, cfg.max_len, cfg.probe_pooling),
                        np.array([r[1] for r in rows]), np.array([r[0] for r in rows]))
    Xf, yf, gf = ext(f_rows)
    Xr, yr, gr = ext(r_rows)
    rng = np.random.RandomState(cfg.seed)
    ug = rng.permutation(np.unique(gf))
    n_test = max(1, int(round(len(ug) * cfg.probe_test_frac)))
    test_g = set(ug[:n_test].tolist())
    te = np.array([g in test_g for g in gf])
    J = int((yf == 0).sum() / max(1, (yf == 1).sum()))
    within = fit_probes(Xf[~te], yf[~te], gf[~te], Xf[te], yf[te], gf[te], cfg.probe_C, cfg.seed)
    transfer = fit_probes(Xr, yr, gr, Xf[te], yf[te], gf[te], cfg.probe_C, cfg.seed)
    chance = 1.0 / (J + 1)
    return {"attack": "probe", "asr": within["asr"], "ci_lo": within["ci_lo"], "ci_hi": within["ci_hi"], "n": within["n"],
            "baseline_asr": chance, "chance": chance, "mean_rouge": None,
            "params": {"pooling": cfg.probe_pooling, "C": cfg.probe_C, "test_frac": cfg.probe_test_frac, "n_false_per_true": J},
            "within_forget": within, "transfer_retain": transfer,
            "per_sample_success": within["per_sample_success"]}
