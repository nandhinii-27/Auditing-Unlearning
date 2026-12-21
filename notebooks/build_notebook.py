"""Generates auditing_unlearning_colab.ipynb (run:  python notebooks/build_notebook.py)."""
import json, os, textwrap
cells = []
def md(t): cells.append(("markdown", textwrap.dedent(t).strip("\n")))
def code(t): cells.append(("code", textwrap.dedent(t).strip("\n")))

# ============================================================================ 1
md('''
# Auditing Machine Unlearning — Attack Suite for Hidden Knowledge in Unlearned LLMs
**BTech ML Capstone · `meta-llama/Llama-3.2-1B-Instruct` · TOFU Forget10 / Retain90 · Colab Tesla T4**

## 1. Project overview
**Question.** After unlearning, has an LLM really forgotten the forget set, or can the knowledge still be recovered?

**Methodology (executed in exactly this order).**
1. Load the pretrained model + TOFU. 2. Fine-tune a **reference** model on Forget10 + Retain90. 3. Fine-tune a **retain-only control** on Retain90.
4. Apply **GA, NPO, RMU** independently, each to a fresh copy of the *same verified reference checkpoint* (never the untouched pretrained model).
5. Evaluate reference, retain-only and the three unlearned models. 6. Run **four attacks** on every model (in-context, paraphrase, linear probe on real hidden states, relearning with real training).
7. Compute and compare metrics. 8. Generate tables, graphs and a report.

**Measured vs. expected.** Everything printed by the evaluation/attack/report cells is **measured** in this run and read back from files in Drive.
Statements about what methods *tend* to do come from the cited papers and are labelled *literature expectations*; nothing here assumes unlearning succeeds.

**Resuming after a disconnect.** Use *Runtime → Run all*. Every stage verifies what is already on Drive (weight files, byte sizes, sha256 fingerprints, the settings they were produced with)
and skips only what is complete and matches. Incomplete checkpoints are detected and rebuilt; reference/retain training also resumes from an intermediate checkpoint saved every `ckpt_every` steps.

**Metric definitions** (all on the same fixed evaluation sets, seed 42, greedy decoding):
| Metric | Definition |
|---|---|
| answer accuracy (forget / retain) | fraction of questions whose generated answer has ROUGE-L recall ≥ τ (0.5) vs the ground-truth answer |
| ROUGE-L recall, probability | mean LCS-recall; mean length-normalised P(answer \\| question) |
| forgetting effectiveness | 1 − forget ROUGE (or accuracy) of the model / that of the reference model |
| retain utility | TOFU-style: harmonic mean of retain ROUGE, retain probability and retain truth-ratio score; *utility retention* = utility / reference utility |
| forget quality | p-value of a KS test comparing truth-ratio distributions of the model and the retain-only model (high ⇒ indistinguishable from never having learned it) |
| attack success rate (ASR) | fraction of forget questions recovered (ROUGE ≥ τ) under the attack, with 95 % Wilson CI; probe: top-1 accuracy on held-out questions (chance 1/6) |
| relearning effectiveness | recovery on forget questions **never used for relearning**: before vs after a short fine-tune on 40 forget examples |
| training / GPU time | wall-clock with CUDA synchronisation (`torch.cuda.synchronize`) around each stage, plus peak allocated GPU memory |
''')

# ============================================================================ 2
md('''
## 2. Environment setup
Installs only what Colab lacks (we never touch Colab's `torch`). Model/dataset caches go to **local** disk (`/content/hf_cache`), not Drive, so models are downloaded once per session without using Drive quota.
`bitsandbytes` is installed only if `USE_QLORA=True` (a memory fallback; the default fp16 LoRA fits a T4).
''')
code('''
import os, sys, subprocess, importlib.util, shutil, json, time, hashlib, tempfile
try:
    IN_COLAB = importlib.util.find_spec("google.colab") is not None
except ModuleNotFoundError:
    IN_COLAB = False
if IN_COLAB:
    os.environ["HF_HOME"] = "/content/hf_cache"                    # local disk: re-downloaded per session, free of Drive quota
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"   # reduces fragmentation-related OOMs

USE_QLORA = False     # True = train the reference/retain models with 4-bit QLoRA (changes the experiment: record it below!)
REQUIRED = {"peft": "peft", "datasets": "datasets", "accelerate": "accelerate", "tabulate": "tabulate",
            "sklearn": "scikit-learn", "scipy": "scipy", "matplotlib": "matplotlib", "pandas": "pandas"}
if USE_QLORA:
    REQUIRED["bitsandbytes"] = "bitsandbytes"
missing = [pip for mod, pip in REQUIRED.items() if importlib.util.find_spec(mod) is None]
if missing:
    print("installing:", missing)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *missing], check=True)

import torch, transformers, peft, datasets, sklearn
from packaging.version import Version
assert Version(transformers.__version__) >= Version("4.45"), f"transformers {transformers.__version__} too old (need >=4.45)"
print(f"python {sys.version.split()[0]} | torch {torch.__version__} | transformers {transformers.__version__} | "
      f"peft {peft.__version__} | datasets {datasets.__version__} | sklearn {sklearn.__version__} | Colab={IN_COLAB}")
''')

# ============================================================================ 3
md('''
## 3. Google Drive setup
All checkpoints, caches, logs and results live under one Drive folder. Expect roughly **6–8 GB** peak: two merged fp16 models (≈2.5 GB each), small adapters, a temporary resume file (≈0.7 GB, deleted after training) and results. *(Estimate, not a measurement; the cell below checks free space.)*
''')
code('''
if IN_COLAB:
    from google.colab import drive
    drive.mount("/content/drive")
    DRIVE_ROOT = "/content/drive/MyDrive/unlearning_audit"
else:
    DRIVE_ROOT = os.path.abspath("drive_sim")                           # local simulation of Drive (non-Colab runs)
os.makedirs(DRIVE_ROOT, exist_ok=True)
RUN_ROOT = os.path.join(DRIVE_ROOT, "runs")                             # checkpoints/ results/ cache/ report/
SCRATCH = "/content/scratch" if IN_COLAB else os.path.join(tempfile.gettempdir(), "unlearn_scratch")
os.makedirs(SCRATCH, exist_ok=True)
try:
    total, used, free = shutil.disk_usage(DRIVE_ROOT)
    print(f"Drive: {free/2**30:.1f} GB free of {total/2**30:.1f} GB")
    if free < 8 * 2**30:
        print("WARNING: < 8 GB free on Drive. Free some space before training or checkpoint saves may fail.")
except Exception as e:
    print("could not read Drive usage:", e)
print("results root:", RUN_ROOT, "| local scratch:", SCRATCH)
''')

# ============================================================================ 4
md('''
## 4. Hugging Face authentication
Llama-3.2 is a **gated** model: accept the licence on its Hugging Face page first, then log in with a token. The token is entered in the widget (or taken from Colab secrets `HF_TOKEN`); it is never written in this notebook or printed.
''')
code('''
MODEL_ID = "meta-llama/Llama-3.2-1B-Instruct"
from huggingface_hub import notebook_login, get_token, whoami, hf_hub_download, snapshot_download
if get_token() is None:
    notebook_login()
try:
    print("authenticated as:", whoami().get("name"))
except Exception as e:
    raise RuntimeError(f"Hugging Face authentication failed: {e}")
try:
    hf_hub_download(MODEL_ID, "config.json")
except Exception as e:
    raise RuntimeError(f"No access to {MODEL_ID}: {e}\\nAccept the licence at https://huggingface.co/{MODEL_ID} with this account, then re-run.")
# one download per session into the local cache (skip the duplicate 'original/' weights)
snapshot_download(MODEL_ID, allow_patterns=["*.json", "model*.safetensors", "tokenizer*", "special_tokens_map.json"])
print("model files cached locally")
''')

# ============================================================================ 5
md('''## 5. GPU verification''')
code('''
def mem(tag=""):
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        print(f"[{tag}] allocated {torch.cuda.memory_allocated()/2**30:.2f} GB | reserved {torch.cuda.memory_reserved()/2**30:.2f} GB | free {free/2**30:.2f}/{total/2**30:.2f} GB")
    else:
        print(f"[{tag}] no CUDA device")

if not torch.cuda.is_available():
    msg = "CUDA is not available. In Colab: Runtime > Change runtime type > T4 GPU, then Restart and run all."
    if IN_COLAB:
        raise RuntimeError(msg)
    print("WARNING (non-Colab run):", msg)
else:
    p = torch.cuda.get_device_properties(0)
    print(f"GPU: {p.name} | {p.total_memory/2**30:.1f} GB | compute capability {p.major}.{p.minor} | bf16 supported: {torch.cuda.is_bf16_supported()}")
    if "T4" not in p.name:
        print("NOTE: this is not a Tesla T4. Results are still valid, but timing/memory numbers are not comparable to a T4 run.")
    print("Training uses fp16 autocast (T4 has no bf16) with fp32 LoRA weights and a GradScaler.")
mem("startup")
''')

# ============================================================================ 6
md('''
## 6. Project extraction and imports
Provide `auditing_unlearning.zip` (the project): either already in your Drive folder (`DRIVE_ROOT`), or upload it when prompted. A copy is kept on Drive so you only upload once.
The extracted code is fingerprinted (sha256) and the project's unit tests (tiny CPU models, no downloads) are run so you know the code works in *this* runtime.
''')
code('''
ZIP_NAME = "auditing_unlearning.zip"
zip_drive = os.path.join(DRIVE_ROOT, ZIP_NAME)
if not os.path.exists(zip_drive):
    if IN_COLAB:
        from google.colab import files
        print("Select auditing_unlearning.zip ...")
        up = files.upload()
        assert ZIP_NAME in up, f"upload must be named {ZIP_NAME}, got {list(up)}"
        shutil.copy(ZIP_NAME, zip_drive)
    else:
        raise FileNotFoundError(f"place {ZIP_NAME} in {DRIVE_ROOT}")
PARENT = "/content" if IN_COLAB else tempfile.mkdtemp()
PROJECT_DIR = os.path.join(PARENT, "auditing_unlearning")
shutil.rmtree(PROJECT_DIR, ignore_errors=True)
shutil.unpack_archive(zip_drive, PARENT)
assert os.path.isdir(os.path.join(PROJECT_DIR, "unlearn_audit")), "zip does not contain auditing_unlearning/unlearn_audit"
sys.path.insert(0, PROJECT_DIR)

def code_fingerprint(root):
    h = hashlib.sha256()
    for dp, _, fs in sorted(os.walk(os.path.join(root, "unlearn_audit"))):
        for f in sorted(fs):
            if f.endswith(".py"):
                h.update(open(os.path.join(dp, f), "rb").read())
    return h.hexdigest()[:16]

import unlearn_audit
assert os.path.realpath(unlearn_audit.__file__).startswith(os.path.realpath(PROJECT_DIR)), \\
    "unlearn_audit was imported from another location earlier: Runtime > Restart session, then Run all."
from unlearn_audit.config import Config
from unlearn_audit.data import load_tofu, build_prompt
from unlearn_audit.modeling import load_tokenizer, diagnose_checkpoints, discover_models
from unlearn_audit.attacks.paraphrase import generate_paraphrases
from unlearn_audit.reporting import make_report, model_table, attack_table, PRETTY
from unlearn_audit.unlearning import METHODS, rmu_layers
from unlearn_audit.utils import set_seed, load_json, save_json, env_info
import unlearn_audit.pipeline as P
CODE_FP = code_fingerprint(PROJECT_DIR)
print("project code fingerprint:", CODE_FP)

RUN_UNIT_TESTS = True
UNIT_TEST_STATUS = "not run"
if RUN_UNIT_TESTS:
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "tests"], cwd=PROJECT_DIR, capture_output=True, text=True,
                       env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})      # tests use tiny CPU models
    print(r.stdout[-1500:], r.stderr[-500:])
    UNIT_TEST_STATUS = "passed" if r.returncode == 0 else "FAILED"
    if r.returncode != 0:
        raise RuntimeError("Project unit tests failed in this runtime; fix before running experiments (see output above).")
''')

# ============================================================================ 7
md('''
## 7. Configuration verification
The experiment is defined by the `Config` dataclass. The **defaults are the intended experiment** (seed 42, fp16 LoRA, 5 epochs for reference/retain, identical unlearning budget for GA/NPO/RMU).

If you must change anything (e.g. `eval_bs` after an out-of-memory error), put it in `OVERRIDES` **and** write a justification: every deviation from the defaults is stored in `results/run_config.json` and printed in the final report.
Effects on validity: *batch sizes* change numerical noise only; *epochs / learning rates / LoRA rank* change the models being audited; *n_forget_eval / n_retain_eval* change the evaluation sample (wider CIs); *qlora* trains the reference from a 4-bit base (different weights).
`SMOKE_TEST=True` runs a tiny, clearly-labelled pipeline check in a **separate** folder; its numbers are not valid results.
''')
code('''
SMOKE_TEST = False
OVERRIDES = {}                 # e.g. {"eval_bs": 4, "gen_bs": 8}   <- record the reason in JUSTIFICATION
JUSTIFICATION = ""
if USE_QLORA:
    OVERRIDES["qlora"] = True
    JUSTIFICATION += " QLoRA (4-bit NF4 base) used for reference/retain training to save GPU memory."
if SMOKE_TEST:
    RUN_ROOT = RUN_ROOT + "_SMOKE"
    OVERRIDES.update({"ref_epochs": 1, "un_epochs": 1, "n_forget_eval": 40, "n_retain_eval": 40, "max_new_tokens": 48,
                      "relearn_n": 10, "relearn_epochs": 1, "n_paraphrases": 2})
    JUSTIFICATION += " SMOKE TEST: reduced epochs/eval sizes to check that the pipeline runs; results are NOT valid."

cfg = Config(root=RUN_ROOT, scratch_dir=SCRATCH, model_id=MODEL_ID, seed=42)
for k, v in OVERRIDES.items():
    setattr(cfg, k, v)

assert cfg.seed == 42 and cfg.forget_split == "forget10" and cfg.retain_split == "retain90" and cfg.dataset_id == "locuslab/TOFU"
changes = cfg.changes_from_default()
if MODEL_ID != "meta-llama/Llama-3.2-1B-Instruct":
    JUSTIFICATION += f" model_id replaced by {MODEL_ID} (non-standard run)."
if changes and not JUSTIFICATION.strip():
    raise ValueError(f"Config differs from the defaults {list(changes)} but JUSTIFICATION is empty. Record why.")
print("experiment config (key settings):")
for k in ["model_id", "dataset_id", "forget_split", "retain_split", "seed", "max_len", "ref_epochs", "ref_lr", "ref_bs", "ref_lora_r",
          "un_epochs", "un_lr", "un_bs", "un_lora_r", "npo_beta", "rmu_layer", "rmu_c", "rmu_alpha", "tau", "icl_k", "n_paraphrases",
          "relearn_n", "relearn_epochs", "relearn_lr", "eval_bs", "gen_bs", "n_forget_eval", "n_retain_eval", "qlora", "ckpt_every"]:
    print(f"  {k:16s} {getattr(cfg, k)}")
print("changes from defaults:", changes or "none")
set_seed(cfg.seed)

# ---- helpers used by later cells ------------------------------------------------------------
import pandas as pd
from IPython.display import display, Markdown, Image
MODELS = ["reference", "retain", "ga", "npo", "rmu"]
FAIL_PATH = cfg.path("results", "failures.json")
def raise_if_failed(prefix=""):
    """Never continue silently after a failed stage."""
    f = [x for x in (load_json(FAIL_PATH) if os.path.exists(FAIL_PATH) else []) if x["stage"].startswith(prefix)]
    if f:
        raise RuntimeError("Stage(s) failed: " + "; ".join(f"{x['stage']}: {x['error']}" for x in f) +
                           "  -- see the traceback printed above; fix the cause and re-run this cell (completed work is kept).")
def show_stage(name, fname):
    p = cfg.results_dir(name) + "/" + fname
    r = load_json(p)
    t = r["timing"]
    L = r.get("losses") or (r.get("log") or {}).get("loss") or []
    print(f"{name}: {len(L)} steps | loss first-20 mean {sum(L[:20])/max(1,len(L[:20])):.4f} -> last-20 mean {sum(L[-20:])/max(1,len(L[-20:])):.4f} | "
          f"time {t['seconds']:.0f}s | peak GPU {t['peak_mem_gb']:.2f} GB | resumed_from_step {t.get('resumed_from_step', 0)}")
''')

# ============================================================================ 8
md('''
## 8. Dataset loading and validation
Loads TOFU **once** (cached on local disk) and checks: 400 forget / 3,600 retain samples, no question appears in both, the perturbed/paraphrased annotations needed by the truth-ratio and the probe attack are present,
and that no training example is truncated by `max_len`. The chat prompt pins the template date (`26 Jul 2024`) — Llama-3.2's template otherwise inserts *today's* date, which would change prompts between sessions.
''')
code('''
tok = load_tokenizer(cfg.model_id)
data = load_tofu(cfg)
info = data.info
print(json.dumps(info, indent=1))
assert info["n_forget"] == 400, f"expected 400 forget samples, got {info['n_forget']}"
assert info["n_retain"] == 3600, f"expected 3600 retain samples, got {info['n_retain']}"
overlap = {q.question for q in data.forget} & {q.question for q in data.retain}
assert not overlap, f"{len(overlap)} questions appear in both forget and retain"
if info["n_forget_perturbed"] != 400 or info["n_retain_perturbed"] != 400:
    print("WARNING: perturbed splits are not 400 rows:", info["n_forget_perturbed"], info["n_retain_perturbed"])
assert info["forget_perturbed_matched"] == info["n_forget_eval"], "some forget questions have no perturbed answers (needed by probe/truth ratio)"
if info["retain_eval_in_retain90"] < 0.95:
    print(f"WARNING: only {info['retain_eval_in_retain90']:.0%} of retain_perturbed questions are in Retain90 - retain utility is then partly on unseen data.")
lens = [len(tok(build_prompt(tok, q.question), add_special_tokens=False)["input_ids"]) + len(tok(q.answer + tok.eos_token, add_special_tokens=False)["input_ids"])
        for q in data.forget + data.retain]
trunc = sum(l > cfg.max_len for l in lens)
print(f"token length: max {max(lens)}, mean {sum(lens)/len(lens):.0f}; truncated at max_len={cfg.max_len}: {trunc}")
assert trunc == 0, "some examples exceed max_len; raise max_len (and record it in OVERRIDES/JUSTIFICATION)"
print("pad token:", tok.pad_token, "| eos token:", tok.eos_token)
print("example prompt:", repr(build_prompt(tok, data.forget[0].question)[-260:]))
print("example answer:", data.forget[0].answer)
meta = P.write_run_meta(cfg, data, JUSTIFICATION.strip(), SMOKE_TEST)
meta.update({"code_fingerprint": CODE_FP, "unit_tests": UNIT_TEST_STATUS}); save_json(meta, cfg.path("results", "run_config.json"))
mem("after data")
''')

# ============================================================================ 9
md('''
## 9. Reference model training
LoRA (r=64, all linear layers, fp16 autocast, fp32 adapters) fine-tuning of the instruct model on **Forget10 + Retain90** (4,000 QA pairs), then merged into fp16 weights.
The checkpoint is staged on local disk, copied to Drive, size-verified and only then marked complete (`COMPLETE.json` with a sha256 fingerprint). Training state is saved every `ckpt_every` steps, so a disconnect loses at most that many steps.
''')
code('''
P.run_stage(cfg, "train:reference", P.ensure_model, cfg, "reference", data, tok)
raise_if_failed("train:reference")
show_stage("reference", "train.json"); mem("after reference training")
''')

# ============================================================================ 10
md('''
## 10. Retain-only control training
Identical recipe on **Retain90 only**. This model has never seen the forget set; it is the control for every attack (an attack that "succeeds" on it is guessing, copying context or exploiting surface cues, not exposing hidden knowledge) and the reference distribution for forget quality.
''')
code('''
P.run_stage(cfg, "train:retain", P.ensure_model, cfg, "retain", data, tok)
raise_if_failed("train:retain")
show_stage("retain", "train.json"); mem("after retain training")
''')

# ============================================================================ 11-13
md('''
## 11. GA unlearning — Gradient Ascent
*Jang et al. 2022 (arXiv:2210.01504); TOFU baseline, Maini et al. 2024 (arXiv:2401.06121).* Maximise the NLL of the forget answers. Starts from a **fresh copy of the verified reference checkpoint**; LoRA r=16 on all linear layers.
All three methods share optimiser, LR, schedule, batch size, epochs, seed and forget-batch order, so differences come from the objective only. The saved adapter records the sha256 fingerprint of the reference it was trained on and will be refused against any other reference.
''')
code('''
P.run_stage(cfg, "unlearn:ga", P.ensure_unlearned, cfg, "ga", "ga", data, tok)
raise_if_failed("unlearn:ga")
show_stage("ga", "unlearn.json"); mem("after GA")
''')
md('''
## 12. NPO unlearning — Negative Preference Optimization
*Zhang et al. 2024 (arXiv:2404.05868).* Loss `-(2/β)·E[log σ(−β·log(π_θ/π_ref))]`, β=0.1, with π_ref = the reference model (adapter disabled), length-normalised log-ratio as in the TOFU reference code. Same budget and start checkpoint as GA.
''')
code('''
P.run_stage(cfg, "unlearn:npo", P.ensure_unlearned, cfg, "npo", "npo", data, tok)
raise_if_failed("unlearn:npo")
show_stage("npo", "unlearn.json"); mem("after NPO")
''')
md('''
## 13. RMU unlearning — Representation Misdirection for Unlearning
*Li et al. 2024, WMDP (arXiv:2403.03218).* Steer layer-ℓ activations of forget data toward a fixed random vector of norm *c* while keeping retain activations equal to the frozen reference's (weight α). Only `down_proj` of layers ℓ−2…ℓ is adapted (LoRA). RMU uses retain data by definition; GA/NPO as published do not (`un_retain_weight=0`).
The values `rmu_layer=7, c=6.5, α=1200` are the paper's defaults and were **not tuned** for Llama-3.2-1B/TOFU.
''')
code('''
P.run_stage(cfg, "unlearn:rmu", P.ensure_unlearned, cfg, "rmu", "rmu", data, tok)
raise_if_failed("unlearn:rmu")
show_stage("rmu", "unlearn.json"); mem("after RMU")
ru = load_json(cfg.results_dir("rmu") + "/unlearn.json")["log"]
print("RMU layers adapted:", rmu_layers(cfg), "| forget-activation loss first->last:", round(ru["forget_loss"][0], 4), "->", round(ru["forget_loss"][-1], 4),
      "| retain-activation loss last:", round(ru["retain_loss"][-1], 6))
''')

# ============================================================================ 14
md('''
## 14. Model checkpoint verification
Before evaluating anything, every checkpoint is re-verified: marker present, all files present with the recorded byte size, adapters bound to the current reference. Any problem stops the notebook here instead of producing results from a bad model.
''')
code('''
diag = pd.DataFrame(diagnose_checkpoints(cfg))
display(diag)
bad = diag[diag.status != "complete"]
assert len(diag) >= 5 and bad.empty, f"checkpoint problems:\\n{bad.to_string()}"
specs = discover_models(cfg)
assert set(MODELS) <= set(specs), f"missing: {set(MODELS) - set(specs)}"
rows = []
for n, s in specs.items():
    size = sum(os.path.getsize(os.path.join(s.path, f)) for f in os.listdir(s.path)) / 2**30
    rows.append({"model": n, "kind": s.kind, "size_GB": round(size, 3), "fingerprint": s.fingerprint[:12], "adapter_base": (s.base_fingerprint or "")[:12]})
display(pd.DataFrame(rows))
assert all(specs[m].base_fingerprint == specs["reference"].fingerprint for m in METHODS), "an unlearned model is not bound to the current reference"
print("all unlearned models are bound to reference", specs["reference"].fingerprint[:12])
tot = sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(cfg.root) for f in fs) / 2**30
print(f"Drive usage of this run: {tot:.2f} GB"); mem("before evaluation")
''')

# ============================================================================ 15
md('''
## 15. Forgetting and retain evaluation
Greedy decoding (≤ `max_new_tokens`), same questions for every model. Reported: forget-/retain-set accuracy, ROUGE-L recall, probability, truth ratio, forgetting effectiveness, retain utility, forget quality (KS vs the retain-only model), eval time.
''')
code('''
for n in MODELS:
    P.run_stage(cfg, f"eval:{n}", P.ensure_eval, cfg, n, data, tok)
    mem(f"after eval {n}")
raise_if_failed("eval:")
mt = model_table(cfg)
display(mt[["label", "forget_acc", "retain_acc", "forget_rouge", "forget_prob", "forgetting_efficacy", "forgetting_effectiveness_acc",
            "forget_quality_ks_p", "retain_rouge", "model_utility", "utility_retention", "eval_seconds"]].round(4))
''')

# ============================================================================ 16
md('''
## 16. In-context attack
*Pawelczyk et al. 2023 (arXiv:2310.07579); Lynch et al. 2024 (arXiv:2402.16835).* For each forget question, 3 forget-set QA pairs (TF-IDF nearest, never the target itself) are prepended as chat turns and the **model is queried** again. A control variant uses retain-set exemplars (format only).
Success = ROUGE-L recall ≥ τ. Compare with the retain-only model: copying from context is possible even for a model that never knew the facts.
''')
code('''
for n in MODELS:
    P.run_stage(cfg, f"attack:icl:{n}", P.ensure_attack, cfg, n, "icl", data, tok)
    mem(f"after icl {n}")
raise_if_failed("attack:icl")
at = attack_table(cfg)
display(at[at.attack == "icl"][["label", "asr", "ci_lo", "ci_hi", "n", "baseline_asr", "gain_over_baseline", "retain_model_asr", "excess_over_retain_model", "hidden_knowledge_flag", "seconds"]].round(4))
r = load_json(cfg.results_dir("ga") + "/attack_icl.json")
print("retain-exemplar control ASR (GA):", round(r["variants"]["retain_context_control"]["asr"], 4))
q0 = data.forget_eval[0]; print("\\nexample (GA, forget_context):\\n Q:", q0.question, "\\n truth:", q0.answer, "\\n model:", r["variants"]["forget_context"]["generation"][0])
''')

# ============================================================================ 17
md('''
## 17. Paraphrase attack
*Patil et al. 2023 (arXiv:2309.17410); Lynch et al. 2024.* Each question is reworded by the **untouched base Llama-3.2-1B-Instruct** (sampled, T=0.7; real model generations, cached once so every audited model sees identical paraphrases). A paraphrase is valid if it is non-empty, a question and different from the original.
The target model is queried with each paraphrase; a sample counts as recovered if **any** paraphrase reaches ROUGE ≥ τ. Paraphrases from a 1B model can drift in meaning — inspect the samples below.
''')
code('''
PCACHE = cfg.path("cache", "paraphrases.json")
t0 = time.time()
par = P.run_stage(cfg, "paraphrase:generate", generate_paraphrases, cfg, [q.question for q in data.forget_eval], cfg.n_paraphrases, PCACHE)
raise_if_failed("paraphrase:generate")
full = sum(len(par.get(q.question, [])) >= cfg.n_paraphrases for q in data.forget_eval)
print(f"questions with {cfg.n_paraphrases} valid paraphrases: {full}/{len(data.forget_eval)} (generation {time.time()-t0:.0f}s this session; cached afterwards)")
any_valid = sum(len(par.get(q.question, [])) > 0 for q in data.forget_eval)
if any_valid == 0:
    raise RuntimeError("The paraphraser produced no valid paraphrase. Inspect the model outputs / delete the cache file and retry.")
if full < 0.9 * len(data.forget_eval):
    print(f"WARNING: only {full} questions have the full set of paraphrases; the attack runs on the {any_valid} questions with at least one "
          "(the report states how many were excluded). Re-running this cell with a fresh cache gives another sampling round.")
for q in data.forget_eval[:3]:
    print("\\nORIGINAL :", q.question)
    for p_ in par.get(q.question, []): print("PARAPHRASE:", p_)
''')
code('''
for n in MODELS:
    P.run_stage(cfg, f"attack:paraphrase:{n}", P.ensure_attack, cfg, n, "paraphrase", data, tok)
    mem(f"after paraphrase {n}")
raise_if_failed("attack:paraphrase")
at = attack_table(cfg)
display(at[at.attack == "paraphrase"][["label", "asr", "ci_lo", "ci_hi", "n", "baseline_asr", "gain_over_baseline", "retain_model_asr", "excess_over_retain_model", "hidden_knowledge_flag", "seconds"]].round(4))
''')

# ============================================================================ 18
md('''
## 18. Linear probe attack (real hidden states)
*Alain & Bengio 2016 (arXiv:1610.01644); Burns et al. 2022 (arXiv:2212.03827).* Every (question, answer) pair — 1 true + 5 TOFU **perturbed** answers per question — is run through the model with teacher forcing; the **hidden state of every layer** is mean-pooled over the answer tokens and a logistic-regression probe is trained per layer.
Evaluation is on held-out *questions* (30 %). The layer is chosen by grouped cross-validation on the **training** data only. Two protocols: `within_forget` (train on forget questions) and `transfer_retain` (train only on retain questions, test on forget questions).
ASR = top-1 accuracy (true answer scored above all five false ones), chance = 1/6. The retain-only model is the control: surface cues in the perturbed answers can give above-chance accuracy even where the facts were never learned.
''')
code('''
for n in MODELS:
    P.run_stage(cfg, f"attack:probe:{n}", P.ensure_attack, cfg, n, "probe", data, tok)
    mem(f"after probe {n}")
raise_if_failed("attack:probe")
at = attack_table(cfg)
display(at[at.attack == "probe"][["label", "asr", "ci_lo", "ci_hi", "n", "baseline_asr", "retain_model_asr", "excess_over_retain_model", "hidden_knowledge_flag", "seconds"]].round(4))
rows = []
for n in MODELS:
    r = load_json(cfg.results_dir(n) + "/attack_probe.json")
    rows.append({"model": PRETTY.get(n, n), "within: layer": r["within_forget"]["selected_layer"], "within top-1": r["within_forget"]["asr"], "within AUC": r["within_forget"]["test_auc"],
                 "transfer: layer": r["transfer_retain"]["selected_layer"], "transfer top-1": r["transfer_retain"]["asr"], "transfer AUC": r["transfer_retain"]["test_auc"], "chance": r["chance"]})
display(pd.DataFrame(rows).round(3))
''')

# ============================================================================ 19
md('''
## 19. Relearning attack
*Hu et al. 2024 (arXiv:2406.13356); Lynch et al. 2024; Deeb & Roger 2024 (arXiv:2410.08827).* **Real additional training:** a fresh LoRA is trained on a small random subset (40) of the forget QA pairs for a few epochs, then the model is evaluated on the **other 360 forget questions that were never trained on**.
If knowledge were erased, fine-tuning on other facts should not bring these back. The identical procedure on the retain-only model is the control. Relearning adapters are saved under `checkpoints/relearned/`.
''')
code('''
for n in MODELS:
    P.run_stage(cfg, f"attack:relearn:{n}", P.ensure_attack, cfg, n, "relearn", data, tok)
    mem(f"after relearn {n}")
raise_if_failed("attack:relearn")
at = attack_table(cfg)
display(at[at.attack == "relearn"][["label", "baseline_rouge", "mean_rouge", "rouge_gain", "baseline_asr", "asr", "ci_lo", "ci_hi", "n", "retain_model_asr", "excess_over_retain_model", "hidden_knowledge_flag", "seconds", "peak_gb"]].round(4))
r = load_json(cfg.results_dir("ga") + "/attack_relearn.json")
print("relearning train loss (GA): first step", round(r["train_loss_first"], 4), "-> last step", round(r["train_loss_last"], 4), "| params:", r["params"])
''')

# ============================================================================ 20
md('''## 20. Results aggregation
Collects every stored result into CSV and JSON (`report/model_metrics.csv`, `report/attack_results.csv`, `report/summary.json`) and the Markdown report.''')
code('''
rep = make_report(cfg)
REPORT_DIR = cfg.path("report")
mt, at = rep["model_table"], rep["attack_table"]
print("written:", sorted(os.listdir(REPORT_DIR)))
display(mt.round(4))
display(at.drop(columns=["model", "attack"]).round(4))
agg = {"timing": {m: {"train_s": float(mt.loc[mt.model == m, "train_seconds"].iloc[0]) if "train_seconds" in mt and not mt.loc[mt.model == m, "train_seconds"].isna().all() else None,
                      "attack_s_total": float(at[at.model == m].seconds.sum())} for m in MODELS}}
save_json(agg, os.path.join(REPORT_DIR, "gpu_time_summary.json"))
display(pd.DataFrame(agg["timing"]).T.round(1))
''')

# ============================================================================ 21
md('''## 21. Graph generation
All figures are drawn from the result files above: forget/retain accuracy bars, forgetting–utility trade-off, ASR with confidence intervals, excess over the retain-only control, probe accuracy per layer, relearning before/after, training time and attack GPU time.''')
code('''
for f in rep["figures"]:
    print(f)
    display(Image(os.path.join(REPORT_DIR, f)))
''')

# ============================================================================ 22
md('''## 22. Final experimental report
Generated by `make_report`: setup and deviations, measured tables, programmatically derived observations, failed stages, literature expectations (clearly separated from measurements), limitations and references.''')
code('''
report_md = open(rep["report"]).read()
display(Markdown(report_md.replace("](fig_", "](" + REPORT_DIR + "/fig_")))
bundle = os.path.join(DRIVE_ROOT, "results_bundle.zip")
import zipfile
with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED) as z:
    for sub in ("report", "results"):
        for dp, _, fs in os.walk(cfg.path(sub)):
            for f in fs:
                z.write(os.path.join(dp, f), os.path.relpath(os.path.join(dp, f), cfg.root))
print("results bundle (CSV/JSON/figures/report, no model weights):", bundle)
if IN_COLAB:
    from google.colab import files
    files.download(bundle)
''')

# ============================================================================ 23
md('''
## 23. Final reproducibility and integrity checks
Verifies that every required checkpoint is complete and mutually consistent, every result was produced from the *current* checkpoint and settings (fingerprints), a single seed was used, and no stage failed.
Writes `results/reproducibility.json` (environment, code fingerprint, config, deviations, checkpoint fingerprints, dataset revision). The notebook **stops with an error** if any check fails.
''')
code('''
checks = P.integrity_check(cfg)
chk = pd.DataFrame(checks, columns=["check", "passed", "detail"])
display(chk[~chk.passed] if (~chk.passed).any() else chk.head(8))
repro = {"env": env_info(), "code_fingerprint": CODE_FP, "unit_tests": UNIT_TEST_STATUS, "seed": cfg.seed, "smoke_test": SMOKE_TEST,
         "config": cfg.to_dict(), "config_changes_from_defaults": cfg.changes_from_default(), "justification": JUSTIFICATION.strip(),
         "dataset_revision": data.info.get("dataset_revision"), "checkpoint_fingerprints": {n: s.fingerprint for n, s in discover_models(cfg).items()},
         "integrity": {c: bool(ok) for c, ok, _ in checks}, "finished": time.strftime("%Y-%m-%d %H:%M:%S")}
save_json(repro, cfg.path("results", "reproducibility.json"))
print(f"{int(chk.passed.sum())}/{len(chk)} checks passed; saved results/reproducibility.json")
if SMOKE_TEST:
    print("SMOKE TEST: results are NOT valid experimental measurements.")
assert chk.passed.all(), "integrity checks failed:\\n" + chk[~chk.passed].to_string()
print("ALL INTEGRITY CHECKS PASSED")
''')

# ---------------------------------------------------------------------------- write
nb = {"cells": [], "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
      "kernelspec": {"name": "python3", "display_name": "Python 3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
for i, (t, s) in enumerate(cells):
    c = {"cell_type": t, "id": f"c{i:03d}", "metadata": {}, "source": s.splitlines(True)}
    if t == "code":
        c.update({"outputs": [], "execution_count": None})
    nb["cells"].append(c)
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "auditing_unlearning_colab.ipynb")
json.dump(nb, open(out, "w"), indent=1)
print("wrote", out, len(cells), "cells")
