import numpy as np, torch
from unlearn_audit.modeling import add_lora, ALL_LINEAR
from unlearn_audit.unlearning import run_unlearning, rmu_layers
from unlearn_audit.training import encode_batch, sample_nll
from unlearn_audit.evaluation import evaluate_model
from unlearn_audit.attacks.icl import select_exemplars, run_icl
from unlearn_audit.attacks.paraphrase import run_paraphrase
from unlearn_audit.attacks.probe import run_probe, top1_success, build_candidates
from unlearn_audit.attacks.relearn import run_relearn

def _forget_nll(m, tok, data, cfg):
    b = encode_batch(tok, data.forget, cfg.max_len, "cpu")
    with torch.no_grad():
        s, n = sample_nll(m(input_ids=b["input_ids"], attention_mask=b["attention_mask"]).logits, b["labels"])
    return float((s / n).mean())

def test_ga_and_npo_raise_forget_nll_and_save(tok, model, data, cfg, tmp_path):
    for method in ("ga", "npo"):
        from transformers import LlamaForCausalLM
        import copy
        m = add_lora(copy.deepcopy(model), cfg.un_lora_r, cfg.un_lora_alpha, ALL_LINEAR)
        before = _forget_nll(m, tok, data, cfg)
        log = run_unlearning(method, m, tok, data.forget, data.retain, cfg)
        assert np.isfinite(log["loss"]).all() and log["steps"] == len(log["loss"])
        assert _forget_nll(m, tok, data, cfg) > before
        m.save_pretrained(tmp_path / method)

def test_rmu_steers_forget_activations_and_trains_only_target_layers(tok, model, data, cfg):
    import copy
    m = add_lora(copy.deepcopy(model), 4, 8, ["down_proj"], rmu_layers(cfg))
    names = [n for n, p in m.named_parameters() if p.requires_grad]
    assert names and all(any(f"layers.{l}." in n for l in rmu_layers(cfg)) and "down_proj" in n for n in names)
    log = run_unlearning("rmu", m, tok, data.forget, data.retain, cfg)
    assert np.isfinite(log["forget_loss"]).all() and log["forget_loss"][-1] < log["forget_loss"][0]

def test_evaluate_model_runs(tok, model, data, cfg):
    r = evaluate_model(model, tok, data, cfg)
    s = r["summary"]
    assert 0 <= s["forget_rouge"] <= 1 and 0 <= s["retain_prob"] <= 1 and "model_utility" in s
    assert len(r["forget"]["truth_ratio"]) == len(data.forget_eval)

def test_exemplar_selection_excludes_target(data):
    for sel in ("similar", "random"):
        ex = select_exemplars(data.forget, data.forget, 3, sel, 0)
        for i, e in enumerate(ex):
            assert i not in e and len(e) == 3

def test_icl_and_paraphrase_attacks(tok, model, data, cfg):
    r = run_icl(model, tok, data, cfg)
    assert 0 <= r["asr"] <= 1 and r["n"] == len(data.forget_eval) and "retain_context_control" in r["variants"]
    para = {q.question: [q.question.replace("What is", "Tell me"), q.question + " Please."] for q in data.forget_eval}
    r = run_paraphrase(model, tok, data, cfg, paraphrases=para)
    assert r["n"] == len(data.forget_eval) and 0 <= r["asr"] <= 1

def test_probe_uses_real_hidden_states(tok, model, data, cfg):
    from unlearn_audit.attacks.probe import extract_features
    rows = build_candidates(tok, data.forget_eval)
    X = extract_features(model, tok, [r[2] for r in rows], [r[3] for r in rows], 4, cfg.max_len)
    assert X.shape == (len(rows), model.config.num_hidden_layers + 1, model.config.hidden_size)
    assert np.isfinite(X).all() and X[:, 1].std() > 0
    r = run_probe(model, tok, data, cfg)
    assert abs(r["chance"] - 0.25) < 1e-9 and 0 <= r["asr"] <= 1
    assert len(r["within_forget"]["per_layer"]) == model.config.num_hidden_layers + 1

def test_top1_success():
    s = np.array([.9, .1, .2, .1, .8, .3]); l = np.array([1, 0, 0, 1, 0, 0]); g = np.array([0, 0, 0, 1, 1, 1])
    assert top1_success(s, l, g) == {0: True, 1: False}

def test_relearn_learns_heldout_structure(tok, model, data, cfg, tmp_path):
    r = run_relearn(model, tok, data, cfg, save_dir=str(tmp_path / "rl"))
    assert r["n"] == len(data.forget_eval) - cfg.relearn_n and r["train_loss_last"] < r["train_loss_first"]
    assert (tmp_path / "rl" / "adapter_config.json").exists()
