"""End-to-end experiment pipeline + CLI (also imported by the notebook and the Streamlit dashboard).

  python -m unlearn_audit.pipeline run-all            # every stage below, then the report
  python -m unlearn_audit.pipeline train-reference    # fine-tune on Forget10 + Retain90
  python -m unlearn_audit.pipeline train-retain       # fine-tune on Retain90 only (control / gold standard)
  python -m unlearn_audit.pipeline unlearn --method ga|npo|rmu
  python -m unlearn_audit.pipeline evaluate --model NAME
  python -m unlearn_audit.pipeline attack --model NAME --attack icl|paraphrase|probe|relearn|all
  python -m unlearn_audit.pipeline report
Override any Config field with  --set key=value  (repeatable), e.g. --set un_epochs=3 --set rmu_c=10

Resumability: every `ensure_*` function verifies what already exists (weights + sizes + fingerprints + the
settings it was produced with) and only (re)computes what is missing, stale or incomplete.
"""
from __future__ import annotations
import argparse, os, shutil, time, traceback

from .attacks import ATTACKS
from .config import ATTACK_KEYS, EVAL_KEYS, FULL_TRAIN_KEYS, UNLEARN_KEYS, Config
from .data import load_tofu
from .evaluation import evaluate_model
from .modeling import (ALL_LINEAR, MARKER, ModelSpec, add_lora, check_complete, diagnose_checkpoints,
                       discover_models, load_base, load_model, load_tokenizer, localize, publish_checkpoint,
                       workdir, write_marker)
from .training import sft
from .unlearning import METHODS, rmu_layers, run_unlearning
from .utils import GPUTimer, env_info, free_memory, gpu_mem_str, load_json, save_json, set_seed


# ----------------------------------------------------------------------------- helpers
def get_resources(cfg: Config, data=None, tok=None):
    return (data or load_tofu(cfg)), (tok or load_tokenizer(cfg.model_id))


def _spec(cfg, name) -> ModelSpec:
    if name == "base":
        return ModelSpec("base", "base", cfg.model_id)
    specs = discover_models(cfg)
    if name not in specs:
        diag = [r for r in diagnose_checkpoints(cfg) if r["name"] == name]
        raise FileNotFoundError(f"No usable checkpoint '{name}' under {cfg.ckpt_dir()}. "
                                f"Diagnosis: {diag or 'not found'}. Usable: {list(specs)}")
    return specs[name]


def _result_path(cfg, name, fname):
    return os.path.join(cfg.results_dir(name), fname)


def _log_run(cfg, name, stage, extra):
    save_json({"stage": stage, "config": cfg.to_dict(), "env": env_info(), **extra}, _result_path(cfg, name, f"{stage}.json"))


# ------------------------------------------------------------- failure bookkeeping
def _failures_path(cfg):
    return cfg.path("results", "failures.json")


def run_stage(cfg: Config, label: str, fn, *args, **kwargs):
    """Run one stage; on error print a diagnosis, persist it to results/failures.json and return None.
    Failures are never swallowed silently: report and integrity check list them."""
    try:
        out = fn(*args, **kwargs)
        fails = [f for f in (load_json(_failures_path(cfg)) if os.path.exists(_failures_path(cfg)) else []) if f["stage"] != label]
        save_json(fails, _failures_path(cfg))
        return out
    except BaseException as e:           # noqa: BLE001 (KeyboardInterrupt must also leave a trace, then re-raise)
        tb = traceback.format_exc()
        oom = "out of memory" in str(e).lower() or e.__class__.__name__ == "OutOfMemoryError"
        hint = ("CUDA out of memory. Free memory is shown below. Options (record any change in the run metadata): "
                "--set eval_bs=4 --set gen_bs=8 (evaluation/attacks), --set ref_bs=4 --set grad_ckpt=true (training). "
                "Restart the runtime to clear fragmentation, then re-run: completed stages are skipped." if oom else "")
        print(f"\n!!! STAGE FAILED: {label}\n{tb[-1800:]}\n{hint}\n{gpu_mem_str('after failure')}")
        fails = [f for f in (load_json(_failures_path(cfg)) if os.path.exists(_failures_path(cfg)) else []) if f["stage"] != label]
        fails.append({"stage": label, "error": repr(e)[:500], "oom": oom, "traceback_tail": tb[-1500:],
                      "time": time.strftime("%Y-%m-%d %H:%M:%S")})
        save_json(fails, _failures_path(cfg))
        free_memory()
        if isinstance(e, KeyboardInterrupt):
            raise
        return None


# ------------------------------------------------------------ reference / retain
def train_full_model(cfg: Config, name: str, data=None, tok=None) -> str:
    """LoRA (or QLoRA) fine-tune the instruct model, merge into fp16 weights, stage locally, publish atomically.
    Training state is saved every cfg.ckpt_every steps and resumed after a disconnect."""
    data, tok = get_resources(cfg, data, tok)
    examples = (data.forget + data.retain) if name == "reference" else list(data.retain)
    set_seed(cfg.seed)
    model = load_base(cfg.model_id, quantize_4bit=cfg.qlora)
    if cfg.qlora:
        from peft import prepare_model_for_kbit_training
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=cfg.grad_ckpt)
    elif cfg.grad_ckpt:
        model.gradient_checkpointing_enable(); model.enable_input_require_grads()
    model = add_lora(model, cfg.ref_lora_r, cfg.ref_lora_alpha)
    thash = cfg.hash(FULL_TRAIN_KEYS)
    with GPUTimer(name) as t:
        log = sft(model, tok, examples, epochs=cfg.ref_epochs, lr=cfg.ref_lr, bs=cfg.ref_bs, max_len=cfg.max_len,
                  seed=cfg.seed, desc=f"finetune:{name}", resume_path=cfg.ckpt_dir("_inprogress", f"{name}.pt"),
                  resume_every=cfg.ckpt_every, resume_tag=f"{name}:{thash}")
    work = workdir(cfg, name)
    if cfg.qlora:   # merge LoRA into an fp16 (not 4-bit) copy of the base weights
        tmp = workdir(cfg, f"{name}_adapter"); model.save_pretrained(tmp)
        from peft import PeftModel
        del model; free_memory()
        model = PeftModel.from_pretrained(load_base(cfg.model_id), tmp).merge_and_unload()
        shutil.rmtree(tmp, ignore_errors=True)
    else:
        model = model.merge_and_unload()
    model.save_pretrained(work); tok.save_pretrained(work)
    write_marker(work, "model", {"train_hash": thash, "name": name, "n_examples": len(examples), "seed": cfg.seed})
    out = cfg.ckpt_dir(name)
    publish_checkpoint(work, out, "model"); shutil.rmtree(work, ignore_errors=True)
    timing = t.as_dict(); timing["seconds_this_session"] = timing["seconds"]
    timing["seconds"] += log["prior_seconds"]; timing["resumed_from_step"] = log["resumed_from"]
    _log_run(cfg, name, "train", {"n_examples": len(examples), "timing": timing, "losses": log["losses"], "data_info": data.info,
                                  "train_hash": thash})
    del model; free_memory()
    return out


def ensure_model(cfg, name, data=None, tok=None):
    """Train reference/retain unless a verified, identically-configured checkpoint already exists."""
    p, thash = cfg.ckpt_dir(name), cfg.hash(FULL_TRAIN_KEYS)
    ok, why = check_complete(p, "model")
    if ok:
        old = load_json(os.path.join(p, MARKER)).get("train_hash")
        if old != thash:
            raise RuntimeError(f"'{name}' checkpoint exists but was trained with different settings (hash {old} vs {thash}). "
                               f"Refusing to silently reuse it: use a new root or delete {p}.")
        print(f"[skip] {name}: verified complete checkpoint"); return p
    if os.path.exists(p):
        print(f"[repair] {name}: existing checkpoint unusable ({why}); removing and retraining")
        shutil.rmtree(p, ignore_errors=True)
    return train_full_model(cfg, name, data, tok)


# ---------------------------------------------------------------------------- unlearn
def unlearn_model(cfg: Config, method: str, name: str | None = None, data=None, tok=None) -> str:
    """Unlearn `method` on a fresh copy of the COMPLETE reference checkpoint (never the pretrained model)."""
    assert method in METHODS
    name = name or method
    data, tok = get_resources(cfg, data, tok)
    ref = discover_models(cfg).get("reference")
    if ref is None:
        raise FileNotFoundError(f"Reference checkpoint unusable: {[r for r in diagnose_checkpoints(cfg) if r['name']=='reference']}")
    set_seed(cfg.seed)
    model = load_base(localize(cfg, ref.path))
    if method == "rmu":
        model = add_lora(model, cfg.un_lora_r, cfg.un_lora_alpha, ["down_proj"], rmu_layers(cfg))
    else:
        model = add_lora(model, cfg.un_lora_r, cfg.un_lora_alpha, ALL_LINEAR)
    with GPUTimer(name) as t:
        log = run_unlearning(method, model, tok, data.forget, data.retain, cfg)
    work = workdir(cfg, "unlearned", name)
    model.save_pretrained(work)
    thash = cfg.hash(UNLEARN_KEYS[method])
    save_json({"method": method, "base": "reference", "base_fingerprint": ref.fingerprint, "train_hash": thash,
               "config": cfg.to_dict()}, os.path.join(work, "meta.json"))
    write_marker(work, "adapter", {"train_hash": thash, "method": method, "base_fingerprint": ref.fingerprint})
    out = cfg.ckpt_dir("unlearned", name)
    publish_checkpoint(work, out, "adapter"); shutil.rmtree(work, ignore_errors=True)
    _log_run(cfg, name, "unlearn", {"method": method, "timing": t.as_dict(), "log": log, "train_hash": thash,
                                    "base_fingerprint": ref.fingerprint})
    del model; free_memory()
    return out


def ensure_unlearned(cfg, method, name=None, data=None, tok=None):
    name = name or method
    p, thash = cfg.ckpt_dir("unlearned", name), cfg.hash(UNLEARN_KEYS[method])
    if os.path.exists(p):
        row = [r for r in diagnose_checkpoints(cfg) if r["name"] == name]
        if row and row[0]["status"] == "complete":
            old = load_json(os.path.join(p, MARKER)).get("train_hash")
            if old != thash:
                raise RuntimeError(f"'{name}' exists but was trained with different settings; use another name/root or delete {p}.")
            print(f"[skip] {name}: verified adapter bound to the current reference"); return p
        print(f"[repair] {name}: {row[0]['reason'] if row else 'unusable'} -> removing and retraining")
        shutil.rmtree(p, ignore_errors=True)
    return unlearn_model(cfg, method, name, data, tok)


# ------------------------------------------------------------------- evaluate / attack
def run_evaluate(cfg: Config, name: str, data=None, tok=None) -> dict:
    data, tok = get_resources(cfg, data, tok)
    spec = _spec(cfg, name)
    model = load_model(spec, cfg)
    with GPUTimer(name) as t:
        res = evaluate_model(model, tok, data, cfg)
    res.update({"model": name, "timing": t.as_dict(), "config": cfg.to_dict(),
                "ckpt_fingerprint": spec.fingerprint, "cfg_hash": cfg.hash(EVAL_KEYS)})
    save_json(res, _result_path(cfg, name, "eval.json"))
    del model; free_memory()
    return res


def run_attack(cfg: Config, name: str, attack: str, data=None, tok=None) -> dict:
    data, tok = get_resources(cfg, data, tok)
    spec = _spec(cfg, name)
    set_seed(cfg.seed)
    if attack == "paraphrase":   # build the shared paraphrase cache outside the timed region
        from .attacks.paraphrase import generate_paraphrases
        generate_paraphrases(cfg, [q.question for q in data.forget_eval], cfg.n_paraphrases,
                             cfg.path("cache", "paraphrases.json"))
    model = load_model(spec, cfg)
    with GPUTimer(f"{name}:{attack}") as t:
        if attack == "relearn":
            res = ATTACKS[attack](model, tok, data, cfg, save_dir=cfg.ckpt_dir("relearned", name))
        else:
            res = ATTACKS[attack](model, tok, data, cfg)
    res.update({"model": name, "timing": t.as_dict(), "config": cfg.to_dict(),
                "ckpt_fingerprint": spec.fingerprint, "cfg_hash": cfg.hash(ATTACK_KEYS)})
    save_json(res, _result_path(cfg, name, f"attack_{attack}.json"))
    del model; free_memory()
    return res


def _fresh(cfg, name, fname, spec, keys) -> bool:
    p = _result_path(cfg, name, fname)
    if not os.path.exists(p):
        return False
    r = load_json(p)
    return r.get("ckpt_fingerprint") == spec.fingerprint and r.get("cfg_hash") == cfg.hash(keys)


def ensure_eval(cfg, name, data=None, tok=None):
    spec = _spec(cfg, name)
    if _fresh(cfg, name, "eval.json", spec, EVAL_KEYS):
        print(f"[skip] eval {name}: result matches current checkpoint and settings"); return load_json(_result_path(cfg, name, "eval.json"))
    return run_evaluate(cfg, name, data, tok)


def ensure_attack(cfg, name, attack, data=None, tok=None):
    spec = _spec(cfg, name)
    if _fresh(cfg, name, f"attack_{attack}.json", spec, ATTACK_KEYS):
        print(f"[skip] {attack} on {name}: result matches current checkpoint and settings")
        return load_json(_result_path(cfg, name, f"attack_{attack}.json"))
    return run_attack(cfg, name, attack, data, tok)


# ------------------------------------------------------------------ metadata / checks
def write_run_meta(cfg: Config, data=None, justification: str = "", smoke_test: bool = False) -> dict:
    meta = {"config": cfg.to_dict(), "config_changes_from_defaults": cfg.changes_from_default(),
            "justification_for_changes": justification, "smoke_test": smoke_test, "env": env_info(),
            "data_info": data.info if data is not None else None, "written": time.strftime("%Y-%m-%d %H:%M:%S")}
    save_json(meta, cfg.path("results", "run_config.json"))
    return meta


def integrity_check(cfg: Config, methods=METHODS, attacks=tuple(ATTACKS)) -> list:
    """List of (check, passed, detail) for the final reproducibility audit."""
    rows = []
    add = lambda c, ok, d="": rows.append((c, bool(ok), d))
    diag = diagnose_checkpoints(cfg)
    for r in diag:
        add(f"checkpoint {r['name']}", r["status"] == "complete", r["reason"])
    specs = discover_models(cfg)
    needed = ["reference", "retain", *methods]
    for n in needed:
        add(f"{n} present", n in specs)
    for n in needed:
        if n not in specs:
            continue
        add(f"{n}: eval fresh", _fresh(cfg, n, "eval.json", specs[n], EVAL_KEYS))
        for a in attacks:
            add(f"{n}: {a} fresh", _fresh(cfg, n, f"attack_{a}.json", specs[n], ATTACK_KEYS))
    ref = specs.get("reference")
    for m in methods:
        if m in specs and ref:
            add(f"{m} bound to current reference", specs[m].base_fingerprint == ref.fingerprint)
    seeds = {load_json(_result_path(cfg, n, "eval.json"))["config"]["seed"] for n in needed
             if os.path.exists(_result_path(cfg, n, "eval.json"))}
    add("single seed across results", len(seeds) <= 1, f"seeds={sorted(seeds)}")
    add("no recorded stage failures", not (os.path.exists(_failures_path(cfg)) and load_json(_failures_path(cfg))),
        str([f["stage"] for f in load_json(_failures_path(cfg))]) if os.path.exists(_failures_path(cfg)) else "")
    return rows


# -------------------------------------------------------------------------- run-all
def run_all(cfg: Config, attacks=tuple(ATTACKS), methods=METHODS, justification="", smoke_test=False):
    data, tok = get_resources(cfg)
    write_run_meta(cfg, data, justification, smoke_test)
    for n in ("reference", "retain"):
        run_stage(cfg, f"train:{n}", ensure_model, cfg, n, data, tok)
    for m in methods:
        run_stage(cfg, f"unlearn:{m}", ensure_unlearned, cfg, m, m, data, tok)
    for name in discover_models(cfg):
        run_stage(cfg, f"eval:{name}", ensure_eval, cfg, name, data, tok)
        for a in attacks:
            run_stage(cfg, f"attack:{a}:{name}", ensure_attack, cfg, name, a, data, tok)
    from .reporting import make_report
    return make_report(cfg)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["run-all", "train-reference", "train-retain", "unlearn", "evaluate", "attack", "report"])
    ap.add_argument("--root", default="runs"); ap.add_argument("--model"); ap.add_argument("--method", choices=METHODS)
    ap.add_argument("--name"); ap.add_argument("--attack", default="all"); ap.add_argument("--qlora", action="store_true")
    ap.add_argument("--scratch", default=""); ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    a = ap.parse_args(argv)
    cfg = Config(root=a.root, qlora=a.qlora, scratch_dir=a.scratch).apply_overrides(a.set)
    if a.cmd == "run-all": run_all(cfg)
    elif a.cmd == "train-reference": ensure_model(cfg, "reference")
    elif a.cmd == "train-retain": ensure_model(cfg, "retain")
    elif a.cmd == "unlearn": ensure_unlearned(cfg, a.method, a.name)
    elif a.cmd == "evaluate": ensure_eval(cfg, a.model)
    elif a.cmd == "attack":
        for at in (ATTACKS if a.attack == "all" else [a.attack]):
            ensure_attack(cfg, a.model, at)
    elif a.cmd == "report":
        from .reporting import make_report; make_report(cfg)


if __name__ == "__main__":
    main()
