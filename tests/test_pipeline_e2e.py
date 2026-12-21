"""Whole pipeline (ensure_* stages, integrity layer, reporting) on a tiny randomly-initialised Llama (CPU).
Verifies wiring and file contracts; scientific conclusions require the real 1B run on a GPU."""
import os
from unlearn_audit import pipeline
from unlearn_audit.modeling import discover_models, diagnose_checkpoints, write_marker
from unlearn_audit.utils import save_json
from unlearn_audit.reporting import make_report


def _save_full(model, tok, cfg, name):
    p = cfg.ckpt_dir(name); model.save_pretrained(p); tok.save_pretrained(p); write_marker(p, "model", {"train_hash": cfg.hash(pipeline.FULL_TRAIN_KEYS)})


def test_end_to_end(tok, model, data, cfg):
    for n in ("reference", "retain"):
        _save_full(model, tok, cfg, n)
    save_json({q.question: [q.question + " ?", q.question + " please?"] for q in data.forget_eval}, cfg.path("cache", "paraphrases.json"))
    pipeline.write_run_meta(cfg, None, "unit test", smoke_test=True)
    for m in ("ga", "npo", "rmu"):
        pipeline.ensure_unlearned(cfg, m, m, data, tok)
    specs = discover_models(cfg)
    assert set(specs) == {"reference", "retain", "ga", "npo", "rmu"}
    for name in specs:
        pipeline.ensure_eval(cfg, name, data, tok)
        for a in ("icl", "paraphrase", "probe", "relearn"):
            r = pipeline.ensure_attack(cfg, name, a, data, tok)
            assert r["timing"]["seconds"] > 0 and r["ckpt_fingerprint"] == specs[name].fingerprint
    assert os.path.exists(cfg.ckpt_dir("relearned", "ga", "adapter_config.json"))
    # second pass must skip everything (resume) and integrity must pass
    import io, contextlib
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        for name in specs:
            pipeline.ensure_eval(cfg, name, data, tok)
    assert buf.getvalue().count("[skip]") == 5
    assert all(ok for _, ok, _ in pipeline.integrity_check(cfg)), pipeline.integrity_check(cfg)
    rep = make_report(cfg)
    assert len(rep["model_table"]) == 5 and len(rep["attack_table"]) == 20
    assert {"fig_asr.png", "fig_relearn.png", "fig_forget_retain_bars.png"} <= set(rep["figures"])
    assert "SMOKE TEST" in open(rep["report"]).read() and os.path.exists(os.path.join(cfg.path("report"), "summary.json"))


def test_run_stage_records_failure_and_clears_on_success(cfg):
    assert pipeline.run_stage(cfg, "demo", lambda: 1 / 0) is None
    assert [f["stage"] for f in pipeline.load_json(pipeline._failures_path(cfg))] == ["demo"]
    assert pipeline.run_stage(cfg, "demo", lambda: 5) == 5
    assert pipeline.load_json(pipeline._failures_path(cfg)) == []
