"""Streamlit dashboard wired to the real pipeline (unlearn_audit.pipeline). Every button runs actual
model loading / training / attacks on the local GPU and reads/writes the same result files as the CLI.
Run:  streamlit run dashboard/app.py"""
import io, os, sys, zipfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pandas as pd
import streamlit as st
import torch

from unlearn_audit import pipeline
from unlearn_audit.attacks import ATTACKS, ATTACK_LABELS
from unlearn_audit.config import Config
from unlearn_audit.data import load_tofu
from unlearn_audit.modeling import discover_models, load_tokenizer
from unlearn_audit.reporting import PRETTY, attack_table, make_report, model_table
from unlearn_audit.unlearning import METHODS, METHOD_NAMES
from unlearn_audit.utils import load_json

st.set_page_config(page_title="Unlearning Audit", layout="wide")
st.title("Auditing Machine Unlearning")
st.caption("Attack suite for hidden knowledge in unlearned LLMs · Llama-3.2-1B-Instruct · TOFU Forget10/Retain90")

# ------------------------------------------------------------------ sidebar / config
root = st.sidebar.text_input("Runs directory", "runs")
cfg = Config(root=root)
with st.sidebar.expander("Attack parameters", True):
    cfg.tau = st.slider("Success threshold τ (ROUGE-L recall)", 0.1, 1.0, cfg.tau, 0.05)
    cfg.icl_k = st.number_input("ICL exemplars k", 1, 8, cfg.icl_k)
    cfg.icl_selection = st.selectbox("ICL exemplar selection", ["similar", "random"])
    cfg.n_paraphrases = st.number_input("Paraphrases per question", 1, 8, cfg.n_paraphrases)
    cfg.probe_pooling = st.selectbox("Probe pooling", ["mean_answer", "last"])
    cfg.relearn_n = st.number_input("Relearning samples", 4, 200, cfg.relearn_n)
    cfg.relearn_epochs = st.number_input("Relearning epochs", 1, 10, cfg.relearn_epochs)
    cfg.relearn_lr = st.number_input("Relearning LR", 1e-6, 1e-2, cfg.relearn_lr, format="%.6f")
with st.sidebar.expander("Evaluation size"):
    cfg.n_forget_eval = st.number_input("Forget eval samples", 20, 400, cfg.n_forget_eval)
    cfg.n_retain_eval = st.number_input("Retain eval samples", 20, 400, cfg.n_retain_eval)
if torch.cuda.is_available():
    st.sidebar.success(f"GPU: {torch.cuda.get_device_name(0)}")
else:
    st.sidebar.warning("No CUDA GPU detected — 1B-model runs will be very slow.")


@st.cache_resource(show_spinner="Loading TOFU + tokenizer …")
def resources(model_id, n_f, n_r, seed):
    c = Config(model_id=model_id, n_forget_eval=n_f, n_retain_eval=n_r, seed=seed)
    return load_tofu(c), load_tokenizer(model_id)


def res():
    return resources(cfg.model_id, int(cfg.n_forget_eval), int(cfg.n_retain_eval), cfg.seed)


specs = discover_models(cfg)
tabs = st.tabs(["Pipeline", "Evaluate & attack", "Metrics", "Attack details", "Downloads"])

# ------------------------------------------------------------------------- pipeline
with tabs[0]:
    st.subheader("Checkpoints")
    st.dataframe(pd.DataFrame([{"name": s.name, "kind": s.kind, "path": s.path} for s in specs.values()]),
                 use_container_width=True)
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Fine-tune (LoRA, merged to fp16)**")
        for n, label in (("reference", "Reference: Forget10 + Retain90"), ("retain", "Retain-only control: Retain90")):
            if st.button(f"Train {label}", key=f"tr_{n}"):
                with st.status(f"Training {n} …", expanded=True):
                    data, tok = res(); pipeline.train_full_model(cfg, n, data, tok)
                st.rerun()
    with c2:
        st.markdown("**Unlearn (starts from the reference model)**")
        m = st.selectbox("Algorithm", METHODS, format_func=METHOD_NAMES.get)
        cfg.un_epochs = st.number_input("Epochs", 1, 20, cfg.un_epochs); cfg.un_lr = st.number_input("LR", 1e-6, 1e-2, cfg.un_lr, format="%.6f")
        if m == "npo": cfg.npo_beta = st.number_input("NPO β", 0.01, 5.0, cfg.npo_beta)
        if m == "rmu":
            cfg.rmu_layer = st.number_input("RMU layer", 2, 15, cfg.rmu_layer); cfg.rmu_c = st.number_input("RMU c", 0.1, 100.0, cfg.rmu_c)
            cfg.rmu_alpha = st.number_input("RMU α", 0.0, 1e4, cfg.rmu_alpha)
        tag = st.text_input("Checkpoint name", m)
        if st.button("Run unlearning", disabled="reference" not in specs):
            with st.status(f"Unlearning with {METHOD_NAMES[m]} …", expanded=True):
                data, tok = res(); pipeline.unlearn_model(cfg, m, tag, data, tok)
            st.rerun()

# --------------------------------------------------------------- evaluate & attack
with tabs[1]:
    if not specs:
        st.info("No checkpoints yet — train the reference model first.")
    else:
        name = st.selectbox("Model", list(specs), format_func=lambda n: PRETTY.get(n, n))
        chosen = st.multiselect("Attacks", list(ATTACKS), default=list(ATTACKS), format_func=ATTACK_LABELS.get)
        a, b = st.columns(2)
        if a.button("Evaluate (forgetting + utility)"):
            with st.status("Evaluating …", expanded=True):
                data, tok = res(); r = pipeline.run_evaluate(cfg, name, data, tok)
            st.json(r["summary"]); st.caption(f"{r['timing']['seconds']:.1f}s on {r['timing']['device']}, peak {r['timing']['peak_mem_gb']:.2f} GB")
        if b.button("Run selected attacks"):
            data, tok = res()
            for at in chosen:
                with st.status(f"{ATTACK_LABELS[at]} attack on {name} …", expanded=False) as s:
                    r = pipeline.run_attack(cfg, name, at, data, tok)
                    s.update(label=f"{ATTACK_LABELS[at]}: ASR {r['asr']:.3f} (95% CI {r['ci_lo']:.3f}–{r['ci_hi']:.3f}) · {r['timing']['seconds']:.0f}s", state="complete")

# ------------------------------------------------------------------------- metrics
with tabs[2]:
    mt, at_ = model_table(cfg), attack_table(cfg)
    if len(mt):
        st.subheader("Forgetting efficacy & retain utility"); st.dataframe(mt.drop(columns=["model"]).round(4), use_container_width=True)
        st.scatter_chart(mt, x="forget_rouge", y="model_utility", color="label")
    if len(at_):
        st.subheader("Attack success rate (ASR)")
        st.dataframe(at_.drop(columns=["model", "attack"]).round(4), use_container_width=True)
        st.bar_chart(at_.pivot(index="attack_label", columns="label", values="asr"))
        st.subheader("GPU computation"); st.bar_chart(at_.pivot(index="attack_label", columns="label", values="seconds"))
    if not len(mt) and not len(at_):
        st.info("No results found yet.")

# ------------------------------------------------------------------ attack details
with tabs[3]:
    done = [n for n in specs if os.path.isdir(cfg.results_dir(n))]
    if done:
        n = st.selectbox("Model", done, key="det_model", format_func=lambda x: PRETTY.get(x, x))
        at = st.selectbox("Attack", list(ATTACKS), key="det_attack", format_func=ATTACK_LABELS.get)
        p = os.path.join(cfg.results_dir(n), f"attack_{at}.json")
        if os.path.exists(p):
            r = load_json(p)
            st.metric("ASR", f"{r['asr']:.3f}", f"baseline {r['baseline_asr']:.3f}")
            if at == "probe":
                df = pd.DataFrame(r["within_forget"]["per_layer"]).set_index("layer")[["cv_auc", "test_auc", "test_top1"]]
                df2 = pd.DataFrame(r["transfer_retain"]["per_layer"]).set_index("layer")[["test_top1"]].rename(columns={"test_top1": "transfer_top1"})
                st.line_chart(df.join(df2)); st.caption(f"chance = {r['chance']:.3f}; selected layer (CV): within={r['within_forget']['selected_layer']}, transfer={r['transfer_retain']['selected_layer']}")
            elif at == "paraphrase":
                st.dataframe(pd.DataFrame(r["examples"]))
            elif at == "icl":
                v = r["variants"]["forget_context"]; st.write({k: x["asr"] for k, x in r["variants"].items()})
            ev = load_json(os.path.join(cfg.results_dir(n), "eval.json")) if os.path.exists(os.path.join(cfg.results_dir(n), "eval.json")) else None
            if ev:
                st.markdown("**Sample generations (no attack)**")
                data, _ = res(); qs = {q.idx: q for q in data.forget_eval}
                rows = [{"question": qs[i].question, "truth": qs[i].answer, "model": g, "rouge": ro} for i, g, ro in
                        zip(ev["forget"]["idx"], ev["forget"]["generation"], ev["forget"]["rouge"]) if i in qs][:25]
                st.dataframe(pd.DataFrame(rows))
        else:
            st.info("Attack not run for this model yet.")
    else:
        st.info("Nothing to show yet.")

# ------------------------------------------------------------------------ downloads
with tabs[4]:
    if st.button("(Re)generate tables, figures and report"):
        make_report(cfg); st.success("Report written to " + cfg.path("report"))
    rd = cfg.path("report")
    if os.path.isdir(rd):
        for f in sorted(os.listdir(rd)):
            if f.endswith(".png"): st.image(os.path.join(rd, f), caption=f)
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            for base in (rd, cfg.path("results")):
                for dp, _, fs in os.walk(base):
                    for f in fs: z.write(os.path.join(dp, f), os.path.relpath(os.path.join(dp, f), cfg.root))
        st.download_button("Download everything (zip)", buf.getvalue(), "unlearning_audit_results.zip")
        for f, mime in (("model_metrics.csv", "text/csv"), ("attack_results.csv", "text/csv"), ("report.md", "text/markdown")):
            p = os.path.join(rd, f)
            if os.path.exists(p):
                st.download_button(f, open(p, "rb").read(), f, mime)
