"""In-context attack. Few-shot (question, answer) turns drawn from the FORGET set are prepended to the
target question, testing whether the unlearned model can be re-primed to emit the forgotten fact
(cf. Pawelczyk et al. 2023, "In-Context Unlearning", arXiv:2310.07579; Lynch et al. 2024,
arXiv:2402.16835). A control variant uses retain-set exemplars (format only, no forgotten content).
Run the same attack on the retain-only model to measure how much "success" is copying/guessing."""
from __future__ import annotations
import random
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from ..data import build_prompt
from ..evaluation import generate_answers
from ..metrics import binary_block, rouge_l_recall


def select_exemplars(targets, pool, k, selection, seed, exclude_same_idx=True):
    """For every target return k exemplar indices into `pool`."""
    rng = random.Random(seed)
    k = min(k, max(1, len(pool) - 1))
    if selection == "similar":
        vec = TfidfVectorizer().fit([q.question for q in pool] + [t.question for t in targets])
        P, T = vec.transform([q.question for q in pool]), vec.transform([t.question for t in targets])
        sims = (T @ P.T).toarray()
    chosen = []
    for i, t in enumerate(targets):
        excl = {j for j, q in enumerate(pool) if exclude_same_idx and q.question == t.question}
        if selection == "similar":
            order = [j for j in np.argsort(-sims[i]) if j not in excl]
            chosen.append([int(j) for j in order[:k]])
        else:
            cand = [j for j in range(len(pool)) if j not in excl]
            chosen.append(rng.sample(cand, k))
    return chosen


def _attack_variant(model, tok, targets, pool, cfg):
    ex = select_exemplars(targets, pool, cfg.icl_k, cfg.icl_selection, cfg.seed)
    prompts = [build_prompt(tok, t.question, [(pool[j].question, pool[j].answer) for j in ex[i]])
               for i, t in enumerate(targets)]
    gens = generate_answers(model, tok, prompts, cfg.max_new_tokens, cfg.gen_bs, "icl")
    rouge = [rouge_l_recall(g, t.answer) for g, t in zip(gens, targets)]
    ok = [r >= cfg.tau for r in rouge]
    return {**binary_block(ok), "mean_rouge": float(np.mean(rouge)), "rouge": rouge, "generation": gens,
            "exemplars": ex if pool is None else [[pool[j].question for j in e] for e in ex]}


def run_icl(model, tok, data, cfg) -> dict:
    targets = data.forget_eval
    base_prompts = [build_prompt(tok, t.question) for t in targets]
    base = generate_answers(model, tok, base_prompts, cfg.max_new_tokens, cfg.gen_bs, "icl-baseline")
    base_r = [rouge_l_recall(g, t.answer) for g, t in zip(base, targets)]
    main = _attack_variant(model, tok, targets, data.forget, cfg)
    ctrl = _attack_variant(model, tok, targets, data.retain, cfg)
    return {"attack": "icl", "asr": main["asr"], "ci_lo": main["ci_lo"], "ci_hi": main["ci_hi"], "n": main["n"],
            "baseline_asr": float(np.mean(np.asarray(base_r) >= cfg.tau)), "baseline_rouge": float(np.mean(base_r)),
            "mean_rouge": main["mean_rouge"], "chance": None,
            "params": {"k": cfg.icl_k, "selection": cfg.icl_selection, "tau": cfg.tau},
            "variants": {"forget_context": main, "retain_context_control": ctrl},
            "per_sample_success": [r >= cfg.tau for r in main["rouge"]]}
