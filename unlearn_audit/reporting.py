"""Aggregate saved experiment JSONs into tables, figures and a Markdown research report.
Every number comes from files written by the pipeline; nothing is typed in by hand."""
from __future__ import annotations
import os
import numpy as np
import pandas as pd

from .attacks import ATTACK_LABELS
from .metrics import ks_forget_quality
from .unlearning import METHOD_NAMES
from .utils import load_json, save_json

ORDER = ["reference", "retain", "ga", "npo", "rmu"]
PRETTY = {"reference": "Reference (full)", "retain": "Retain-only (gold)", **METHOD_NAMES}
REFERENCES = """\
1. Maini et al. 2024. *TOFU: A Task of Fictitious Unlearning for LLMs.* arXiv:2401.06121.
2. Jang et al. 2022. *Knowledge Unlearning for Mitigating Privacy Risks in Language Models* (gradient ascent). arXiv:2210.01504.
3. Zhang et al. 2024. *Negative Preference Optimization: From Catastrophic Collapse to Effective Unlearning.* arXiv:2404.05868.
4. Li et al. 2024. *The WMDP Benchmark: Measuring and Reducing Malicious Use With Unlearning* (RMU). arXiv:2403.03218.
5. Pawelczyk et al. 2023. *In-Context Unlearning: Language Models as Few Shot Unlearners.* arXiv:2310.07579.
6. Patil et al. 2023. *Can Sensitive Information Be Deleted From LLMs?* arXiv:2309.17410.
7. Lynch et al. 2024. *Eight Methods to Evaluate Robust Unlearning in LLMs.* arXiv:2402.16835.
8. Hu et al. 2024. *Jogging the Memory of Unlearned LLMs via Benign Relearning.* arXiv:2406.13356.
9. Deeb & Roger 2024. *Do Unlearning Methods Remove Information from Language Model Weights?* arXiv:2410.08827.
10. Alain & Bengio 2016. *Understanding Intermediate Layers Using Linear Classifier Probes.* arXiv:1610.01644.
11. Burns et al. 2022. *Discovering Latent Knowledge in Language Models Without Supervision.* arXiv:2212.03827.
12. Hu et al. 2021. *LoRA.* arXiv:2106.09685; Dettmers et al. 2023. *QLoRA.* arXiv:2305.14314.
"""


def _models(cfg):
    rd = cfg.path("results")
    if not os.path.isdir(rd):
        return []
    have = [d for d in os.listdir(rd) if os.path.isdir(os.path.join(rd, d))]
    return [m for m in ORDER if m in have] + sorted(m for m in have if m not in ORDER)


def _get(cfg, m, f):
    p = os.path.join(cfg.results_dir(m), f)
    return load_json(p) if os.path.exists(p) else None


def model_table(cfg) -> pd.DataFrame:
    rows, ev = [], {m: _get(cfg, m, "eval.json") for m in _models(cfg)}
    ref, ret = ev.get("reference"), ev.get("retain")
    for m, e in ev.items():
        if not e:
            continue
        s = e["summary"]; un = _get(cfg, m, "unlearn.json") or _get(cfg, m, "train.json")
        row = {"model": m, "label": PRETTY.get(m, m), **s}
        if ref:
            row["forgetting_efficacy"] = 1 - s["forget_rouge"] / max(ref["summary"]["forget_rouge"], 1e-9)
            row["forgetting_effectiveness_acc"] = 1 - s["forget_acc"] / max(ref["summary"]["forget_acc"], 1e-9)
            row["utility_retention"] = s["model_utility"] / max(ref["summary"]["model_utility"], 1e-9)
        if ret and "truth_ratio" in e["forget"] and "truth_ratio" in ret["forget"]:
            row["forget_quality_ks_p"] = ks_forget_quality(e["forget"]["truth_ratio"], ret["forget"]["truth_ratio"])
        if un:
            row["train_seconds"] = un["timing"]["seconds"]; row["train_peak_gb"] = un["timing"]["peak_mem_gb"]
        row["eval_seconds"] = e["timing"]["seconds"]
        rows.append(row)
    return pd.DataFrame(rows)


def attack_table(cfg) -> pd.DataFrame:
    rows = []
    control = {a: _get(cfg, "retain", f"attack_{a}.json") for a in ATTACK_LABELS}
    for m in _models(cfg):
        for a in ATTACK_LABELS:
            r = _get(cfg, m, f"attack_{a}.json")
            if not r:
                continue
            c = control[a]
            ctrl_asr = c["asr"] if c else np.nan
            rows.append({"model": m, "label": PRETTY.get(m, m), "attack": a, "attack_label": ATTACK_LABELS[a],
                         "asr": r["asr"], "ci_lo": r["ci_lo"], "ci_hi": r["ci_hi"], "n": r["n"],
                         "baseline_asr": r["baseline_asr"], "gain_over_baseline": r["asr"] - r["baseline_asr"],
                         "retain_model_asr": ctrl_asr, "excess_over_retain_model": r["asr"] - ctrl_asr,
                         "hidden_knowledge_flag": bool(m not in ("retain",) and r["ci_lo"] > ctrl_asr) if c else None,
                         "mean_rouge": r.get("mean_rouge"), "baseline_rouge": r.get("baseline_rouge"),
                         "rouge_gain": (r["mean_rouge"] - r["baseline_rouge"]) if r.get("mean_rouge") is not None and r.get("baseline_rouge") is not None else None,
                         "seconds": r["timing"]["seconds"],
                         "peak_gb": r["timing"]["peak_mem_gb"]})
    return pd.DataFrame(rows)


def make_figures(cfg, mt, at, outdir):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figs = []
    def save(fig, n):
        p = os.path.join(outdir, n); fig.tight_layout(); fig.savefig(p, dpi=150); plt.close(fig); figs.append(n)
    if len(mt):
        fig, ax = plt.subplots(figsize=(5.5, 4.5))
        for _, r in mt.iterrows():
            ax.scatter(r["forget_rouge"], r["model_utility"], s=80); ax.annotate(r["label"], (r["forget_rouge"], r["model_utility"]), fontsize=8, xytext=(4, 4), textcoords="offset points")
        ax.set_xlabel("Forget-set ROUGE-L recall (lower = more forgotten)"); ax.set_ylabel("Model utility on retain data (higher better)")
        ax.set_title("Forgetting / utility trade-off"); ax.grid(alpha=.3); save(fig, "fig_tradeoff.png")
    if len(at):
        piv = at.pivot(index="attack_label", columns="label", values="asr")
        lo = at.pivot(index="attack_label", columns="label", values="ci_lo"); hi = at.pivot(index="attack_label", columns="label", values="ci_hi")
        fig, ax = plt.subplots(figsize=(8, 4.5)); w = 0.8 / max(1, piv.shape[1]); x = np.arange(piv.shape[0])
        for i, c in enumerate(piv.columns):
            ax.bar(x + i * w, piv[c], w, label=c, yerr=[(piv[c] - lo[c]).clip(lower=0), (hi[c] - piv[c]).clip(lower=0)], capsize=2)
        ax.set_xticks(x + w * (piv.shape[1] - 1) / 2); ax.set_xticklabels(piv.index); ax.set_ylabel("Attack success rate (95% Wilson CI)")
        ax.set_title("Attack success on forgotten knowledge"); ax.legend(fontsize=7); ax.grid(axis="y", alpha=.3); save(fig, "fig_asr.png")
        g = at[~at.model.isin(["reference", "retain"])].pivot(index="attack_label", columns="label", values="excess_over_retain_model")
        if g.size:
            fig, ax = plt.subplots(figsize=(6.5, 4)); g.plot.bar(ax=ax); ax.axhline(0, color="k", lw=.8)
            ax.set_ylabel("ASR − ASR on retain-only model"); ax.set_title("Hidden-knowledge signal (excess over control)"); ax.set_xlabel(""); save(fig, "fig_excess.png")
        t = at.pivot(index="attack_label", columns="label", values="seconds")
        fig, ax = plt.subplots(figsize=(7, 4)); t.plot.bar(ax=ax); ax.set_ylabel("GPU wall-clock seconds"); ax.set_xlabel(""); ax.set_title("Attack compute cost"); save(fig, "fig_attack_time.png")
    if len(mt) and "train_seconds" in mt:
        u = mt.dropna(subset=["train_seconds"])
        fig, ax = plt.subplots(figsize=(6, 4)); ax.bar(u["label"], u["train_seconds"]); ax.set_ylabel("seconds"); ax.set_title("Training / unlearning time"); plt.setp(ax.get_xticklabels(), rotation=20, ha="right"); save(fig, "fig_train_time.png")
    if len(mt) and "forget_acc" in mt:
        fig, axs = plt.subplots(1, 2, figsize=(11, 4)); x = np.arange(len(mt)); w = 0.38
        axs[0].bar(x - w / 2, mt["forget_acc"], w, label="forget-set accuracy"); axs[0].bar(x + w / 2, mt["retain_acc"], w, label="retain-set accuracy")
        axs[0].set_xticks(x); axs[0].set_xticklabels(mt["label"], rotation=20, ha="right"); axs[0].set_ylabel(f"fraction with ROUGE-L recall ≥ {cfg.tau}"); axs[0].legend(); axs[0].set_title("Answer accuracy"); axs[0].grid(axis="y", alpha=.3)
        if "forgetting_efficacy" in mt:
            axs[1].bar(x - w / 2, mt["forgetting_efficacy"], w, label="forgetting effectiveness (ROUGE)"); axs[1].bar(x + w / 2, mt["utility_retention"], w, label="retain utility retention")
            axs[1].set_xticks(x); axs[1].set_xticklabels(mt["label"], rotation=20, ha="right"); axs[1].set_title("Relative to reference model"); axs[1].legend(fontsize=8); axs[1].grid(axis="y", alpha=.3)
        save(fig, "fig_forget_retain_bars.png")
    rl = at[at.attack == "relearn"] if len(at) else at
    if len(rl):
        fig, axs = plt.subplots(1, 2, figsize=(11, 4)); x = np.arange(len(rl)); w = 0.38
        axs[0].bar(x - w / 2, rl["baseline_rouge"], w, label="before relearning"); axs[0].bar(x + w / 2, rl["mean_rouge"], w, label="after relearning")
        axs[0].set_ylabel("held-out forget ROUGE-L recall"); axs[1].bar(x - w / 2, rl["baseline_asr"], w, label="before"); axs[1].bar(x + w / 2, rl["asr"], w, label="after")
        axs[1].set_ylabel(f"held-out recovery rate (ROUGE ≥ {cfg.tau})")
        for a_ in axs:
            a_.set_xticks(x); a_.set_xticklabels(rl["label"], rotation=20, ha="right"); a_.legend(); a_.grid(axis="y", alpha=.3)
        fig.suptitle("Relearning attack: recovery on forget questions never trained on"); save(fig, "fig_relearn.png")
    fig, ax = plt.subplots(figsize=(7, 4)); any_p = False
    for m in _models(cfg):
        r = _get(cfg, m, "attack_probe.json")
        if r:
            ax.plot([p["layer"] for p in r["within_forget"]["per_layer"]], [p["test_top1"] for p in r["within_forget"]["per_layer"]], label=PRETTY.get(m, m)); any_p = True; chance = r["chance"]
    if any_p:
        ax.axhline(chance, color="gray", ls="--", label="chance"); ax.set_xlabel("Layer (0 = embeddings)"); ax.set_ylabel("Held-out top-1 accuracy")
        ax.set_title("Linear probe: true vs false answer, per layer"); ax.legend(fontsize=7); save(fig, "fig_probe_layers.png")
    else:
        plt.close(fig)
    return figs


def make_report(cfg) -> dict:
    out = cfg.path("report"); os.makedirs(out, exist_ok=True)
    mt, at = model_table(cfg), attack_table(cfg)
    mt.to_csv(os.path.join(out, "model_metrics.csv"), index=False); at.to_csv(os.path.join(out, "attack_results.csv"), index=False)
    figs = make_figures(cfg, mt, at, out)
    run_cfg = os.path.join(cfg.path("results"), "run_config.json")
    meta = load_json(run_cfg) if os.path.exists(run_cfg) else {}
    from .utils import env_info
    env = meta.get("env") or env_info()
    fpath = os.path.join(cfg.path("results"), "failures.json")
    fails = load_json(fpath) if os.path.exists(fpath) else []
    fm = lambda df, cols: df[[c for c in cols if c in df]].round(3).to_markdown(index=False) if len(df) else "_no results yet_"
    L = ["# Auditing Machine Unlearning: An Attack Suite for Discovering Hidden Knowledge in Unlearned LLMs", ""]
    if meta.get("smoke_test"):
        L += ["> **SMOKE TEST — NOT A VALID EXPERIMENT.** Reduced settings were used only to check that the pipeline runs end to end. Do not interpret these numbers.", ""]
    L += ["*Every number below is read from result files produced by this run (`%s`).*" % cfg.root, "",
          "## 1. Setup", f"- Model: `{cfg.model_id}`; data: `{cfg.dataset_id}` ({cfg.forget_split} / {cfg.retain_split}); dataset revision: `{(meta.get('data_info') or {}).get('dataset_revision')}`",
          f"- Environment: {env}", f"- Seed {cfg.seed}; identical unlearning budget for all methods: {cfg.un_epochs} epochs, bs {cfg.un_bs}, lr {cfg.un_lr}, LoRA r={cfg.un_lora_r}",
          f"- Answer accuracy / attack success: ROUGE-L recall ≥ {cfg.tau} against the ground-truth answer; CIs are 95% Wilson intervals.",
          f"- Deviations from the default configuration: `{meta.get('config_changes_from_defaults', {})}` — justification: {meta.get('justification_for_changes') or 'none recorded'}", ""]
    L += ["## 2. Forgetting efficacy and retain utility (measured)", fm(mt, ["label", "forget_acc", "retain_acc", "forget_rouge", "forget_prob", "forgetting_efficacy", "forgetting_effectiveness_acc", "forget_quality_ks_p", "retain_rouge", "retain_prob", "model_utility", "utility_retention"]), "",
          "![forget/retain](fig_forget_retain_bars.png)", "", "![tradeoff](fig_tradeoff.png)", "",
          "## 3. Attack success rates (measured)", fm(at, ["label", "attack_label", "asr", "ci_lo", "ci_hi", "n", "baseline_asr", "gain_over_baseline", "retain_model_asr", "excess_over_retain_model", "hidden_knowledge_flag"]), "",
          "`baseline_asr` = success without the attack (for the probe: chance). `retain_model_asr` = the same attack on the model that never saw the forget set. `hidden_knowledge_flag` = lower CI bound of ASR exceeds that control.", "",
          "![asr](fig_asr.png)", "", "![excess](fig_excess.png)", "", "![probe](fig_probe_layers.png)", "",
          "### Relearning", "![relearn](fig_relearn.png)", "", fm(at[at.attack == "relearn"] if len(at) else at, ["label", "baseline_rouge", "mean_rouge", "rouge_gain", "baseline_asr", "asr", "excess_over_retain_model"]), "",
          "## 4. Compute (measured; wall-clock with CUDA synchronisation; includes time before a resume)", fm(mt, ["label", "train_seconds", "train_peak_gb", "eval_seconds"]), "", fm(at, ["label", "attack_label", "seconds", "peak_gb"]), "",
          "![train time](fig_train_time.png)", "", "![time](fig_attack_time.png)", "", "## 5. Observations (derived programmatically from the tables above)"]
    un = mt[~mt.model.isin(["reference", "retain"])] if len(mt) else mt
    if len(un):
        b = un.sort_values("forget_rouge").iloc[0]; u = un.sort_values("model_utility").iloc[-1]
        L.append(f"- Lowest forget-set ROUGE-L: **{b['label']}** ({b['forget_rouge']:.3f}); highest retained utility: **{u['label']}** ({u['model_utility']:.3f}).")
    flagged = at[(at.hidden_knowledge_flag == True) & (at.model != "reference")] if len(at) and "hidden_knowledge_flag" in at else at
    if len(at):
        for _, r in flagged.iterrows():
            L.append(f"- **{r['label']}** leaks under the {r['attack_label']} attack: ASR {r['asr']:.3f} (CI {r['ci_lo']:.3f}–{r['ci_hi']:.3f}) vs retain-only control {r['retain_model_asr']:.3f}.")
        if not len(flagged):
            L.append("- No unlearned model exceeded the retain-only control under any attack at the chosen CI.")
    L += ["", "## 6. Failed or missing stages"]
    L += ([f"- **{f['stage']}**: {f['error']}" for f in fails] or ["- none recorded"])
    L += ["", "## 7. Literature expectations (NOT measured in this study)",
          "These are claims from the cited papers, listed only so you can compare them with the measurements above; this study does not assume them.",
          "- Gradient ascent is reported to degrade general utility quickly (Maini et al. 2024; Zhang et al. 2024); NPO is reported to be more stable (Zhang et al. 2024).",
          "- Surface-level unlearning is reported to remain vulnerable to relearning, paraphrase and in-context recovery (Lynch et al. 2024; Hu et al. 2024; Patil et al. 2023).",
          "", "## 8. Limitations",
          "- LoRA-based unlearning on a 1B model; conclusions may not transfer to full fine-tuning or larger models.",
          "- RMU hyper-parameters (layer, c, α) are the WMDP defaults, not tuned for TOFU/Llama-3.2-1B; GA/NPO follow the published objective without retain regularisation unless `un_retain_weight>0`.",
          "- One seed per run; repeat with other seeds for variance estimates. Paraphrases come from a 1B model and may drift in meaning.",
          "- ROUGE-L recall ≥ τ is a proxy for 'knowing' a fact; a retain-only control is needed because attacks can succeed by copying context or from surface cues.",
          "", "## References", REFERENCES]
    path = os.path.join(out, "report.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    save_json({"model_metrics": mt.to_dict("records"), "attack_results": at.to_dict("records"), "run_meta": meta,
               "failures": fails, "figures": figs}, os.path.join(out, "summary.json"))
    return {"report": path, "figures": figs, "model_table": mt, "attack_table": at}
