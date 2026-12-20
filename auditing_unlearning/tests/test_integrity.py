import os, shutil, pytest
from unlearn_audit import pipeline
from unlearn_audit.data import _pick_file, build_prompt
from unlearn_audit.modeling import (MARKER, check_complete, diagnose_checkpoints, discover_models, load_model,
                                     write_marker, publish_checkpoint, add_lora, ALL_LINEAR)
from unlearn_audit.unlearning import _layer_hidden
from unlearn_audit.training import encode_batch, sft
import torch, copy


def test_config_json_alone_is_not_a_checkpoint(model, cfg, tok):
    p = cfg.ckpt_dir("reference"); os.makedirs(p)
    model.config.save_pretrained(p)                           # exactly the failure mode of the old check
    assert "reference" not in discover_models(cfg)
    row = diagnose_checkpoints(cfg)[0]
    assert row["status"] == "INCOMPLETE" and "COMPLETE" in row["reason"]


def test_truncated_weights_detected(model, cfg):
    p = cfg.ckpt_dir("retain"); model.save_pretrained(p); write_marker(p, "model")
    assert check_complete(p, "model")[0]
    w = os.path.join(p, "model.safetensors"); data = open(w, "rb").read(); open(w, "wb").write(data[: len(data) // 2])
    ok, why = check_complete(p, "model"); assert not ok and "truncated" in why


def test_publish_is_atomic_and_verified(model, cfg, tmp_path):
    src = str(tmp_path / "src"); model.save_pretrained(src); write_marker(src, "model")
    dst = cfg.ckpt_dir("reference"); publish_checkpoint(src, dst, "model")
    assert check_complete(dst, "model")[0] and not os.path.exists(dst + ".partial")


def test_adapter_bound_to_exact_reference(tok, model, data, cfg):
    for n in ("reference", "retain"):
        p = cfg.ckpt_dir(n); model.save_pretrained(p); write_marker(p, "model")
    pipeline.ensure_unlearned(cfg, "ga", "ga", data, tok)
    spec = discover_models(cfg)["ga"]
    # retrain 'reference' with different weights -> the old adapter must be rejected, never silently reused
    torch.manual_seed(123)
    m2 = copy.deepcopy(model)
    with torch.no_grad():
        for p_ in m2.parameters(): p_.add_(torch.randn_like(p_) * 0.01)
    shutil.rmtree(cfg.ckpt_dir("reference")); m2.save_pretrained(cfg.ckpt_dir("reference")); write_marker(cfg.ckpt_dir("reference"), "model")
    assert "ga" not in discover_models(cfg)
    assert "DIFFERENT reference" in [r for r in diagnose_checkpoints(cfg) if r["name"] == "ga"][0]["reason"]
    with pytest.raises(RuntimeError, match="different reference"):
        load_model(spec, cfg)


def test_changed_train_settings_are_not_silently_reused(model, cfg, tok):
    p = cfg.ckpt_dir("reference"); model.save_pretrained(p); write_marker(p, "model", {"train_hash": "other"})
    with pytest.raises(RuntimeError, match="different settings"):
        pipeline.ensure_model(cfg, "reference")


def test_chat_template_date_is_pinned(tok):
    t = copy.copy(tok); t.chat_template = "{% for m in messages %}{{ m['content'] }}{% endfor %}|{{ date_string }}"
    assert build_prompt(t, "hi").endswith("|26 Jul 2024")


def test_pick_file():
    files = ["README.md", "forget10.json", "forget10_perturbed.json", "data/retain90.parquet", "retain90.json"]
    assert _pick_file(files, "forget10") == "forget10.json"
    assert _pick_file(files, "retain90") == "retain90.json"
    assert _pick_file(files, "retain99") is None


def test_disable_adapter_gives_the_untouched_reference(tok, model, data, cfg):
    """RMU/NPO use adapter-disabled activations/logprobs as the frozen reference: verify that claim."""
    b = encode_batch(tok, data.forget[:3], cfg.max_len, "cpu")
    with torch.no_grad():
        ref = model(input_ids=b["input_ids"], attention_mask=b["attention_mask"], output_hidden_states=True).hidden_states[3]
    m = add_lora(model, 4, 8, ALL_LINEAR)
    for n, p in m.named_parameters():
        if "lora_B" in n: torch.nn.init.normal_(p, std=0.5)
    with torch.no_grad():
        adapted = _layer_hidden(m, b, 2)
        with m.disable_adapter():
            frozen = _layer_hidden(m, b, 2)
    assert not torch.allclose(adapted, ref, atol=1e-4) and torch.allclose(frozen, ref, atol=1e-5)


def test_sft_resume_reproduces_uninterrupted_run(tok, model, data, cfg, tmp_path):
    def run(stop=None, path=None, mdl=None):
        torch.manual_seed(0)
        m = add_lora(copy.deepcopy(model), 4, 8, ALL_LINEAR)
        return m, sft(m, tok, data.retain, epochs=2, lr=5e-3, bs=4, max_len=cfg.max_len, seed=1, resume_path=path,
                      resume_every=2, resume_tag="t", _stop_after=stop)
    _, full = run()
    path = str(tmp_path / "r.pt")
    with pytest.raises(KeyboardInterrupt):
        run(stop=5, path=path)
    assert os.path.exists(path)
    m2, resumed = run(path=path)
    assert resumed["resumed_from"] == 4 and len(resumed["losses"]) == len(full["losses"])
    assert max(abs(a - b) for a, b in zip(full["losses"], resumed["losses"])) < 1e-5
    assert not os.path.exists(path)
