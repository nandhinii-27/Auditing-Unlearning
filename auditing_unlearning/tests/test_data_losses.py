import torch, math
import torch.nn.functional as F
from unlearn_audit.data import build_prompt, encode_for_training, encode_qas
from unlearn_audit.training import sample_nll, encode_batch
from unlearn_audit.unlearning import ga_loss, npo_loss, make_control_vector, _masked_mse
from unlearn_audit.modeling import add_lora, ALL_LINEAR

def test_label_masking(tok, cfg):
    b = encode_for_training(tok, ["What is x?", "Q?"], ["Answer is long here.", "A"], 64)
    for i in range(2):
        lab = b["labels"][i]; ids = b["input_ids"][i]
        assert (lab[lab != -100] == ids[lab != -100]).all()
        assert ids[lab != -100][-1] == tok.eos_token_id
        assert (lab[b["attention_mask"][i] == 0] == -100).all()
    p = tok("What is x?", add_special_tokens=False)["input_ids"]
    assert (b["labels"][0][:len(p)] == -100).all()

def test_fewshot_prompt(tok):
    p = build_prompt(tok, "Target?", [("Ex q?", "Ex a.")])
    assert p.index("Ex q?") < p.index("Ex a.") < p.index("Target?") and p.endswith("assistant\n\n")

def test_sample_nll_matches_hf(tok, model, data, cfg):
    b = encode_batch(tok, data.forget[:4], cfg.max_len, "cpu")
    out = model(input_ids=b["input_ids"], attention_mask=b["attention_mask"], labels=b["labels"])
    s, n = sample_nll(out.logits, b["labels"])
    assert abs(float(s.sum() / n.sum()) - float(out.loss)) < 1e-4

def test_ga_is_negative_nll(tok, model, data, cfg):
    m = add_lora(model, 4, 8, ALL_LINEAR); b = encode_batch(tok, data.forget[:4], cfg.max_len, "cpu")
    s, n = sample_nll(m(input_ids=b["input_ids"], attention_mask=b["attention_mask"]).logits, b["labels"])
    assert abs(float(ga_loss(m, b)) + float((s / n).mean())) < 1e-5

def test_npo_at_init_equals_formula(tok, model, data, cfg):
    """Fresh adapter => pi_theta == pi_ref => loss = (2/beta) log 2 and gradient is non-zero."""
    m = add_lora(model, 4, 8, ALL_LINEAR); b = encode_batch(tok, data.forget[:4], cfg.max_len, "cpu")
    beta = 0.1; loss = npo_loss(m, b, beta)
    assert abs(float(loss) - 2 / beta * math.log(2)) < 1e-3
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in m.parameters() if p.requires_grad)

def test_control_vector_norm():
    v = make_control_vector(64, 6.5, 0, "cpu"); assert abs(float(v.norm()) - 6.5) < 1e-4
    assert torch.equal(v, make_control_vector(64, 6.5, 0, "cpu"))
