import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""   # unit tests run on CPU even on a GPU machine (tiny models)
import os, sys
import pytest, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from unlearn_audit.config import Config
from unlearn_audit.data import QA, TofuData

CORPUS = ["What is the birthplace of author %d? The author was born in city %d in the year %d." % (i, i, 1900 + i) for i in range(60)] \
       + ["user assistant system question answer Cutting Knowledge Date today"]
TEMPLATE = ("{% for m in messages %}{{ '<|start|>' + m['role'] + '\n\n' + m['content'] + '</s>' }}{% endfor %}"
            "{% if add_generation_prompt %}{{ '<|start|>assistant\n\n' }}{% endif %}")


@pytest.fixture(scope="session")
def tok():
    from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
    from transformers import PreTrainedTokenizerFast
    t = Tokenizer(models.BPE()); t.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False); t.decoder = decoders.ByteLevel()
    t.train_from_iterator(CORPUS, trainers.BpeTrainer(vocab_size=400, special_tokens=["<pad>", "<s>", "</s>", "<|start|>"],
                                                       initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    f = PreTrainedTokenizerFast(tokenizer_object=t, pad_token="<pad>", bos_token="<s>", eos_token="</s>")
    f.chat_template = TEMPLATE; f.padding_side = "left"
    return f


@pytest.fixture()
def model(tok):
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=4,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512,
                      pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id, bos_token_id=tok.bos_token_id)
    return LlamaForCausalLM(cfg).eval()


@pytest.fixture()
def cfg(tmp_path):
    return Config(root=str(tmp_path), max_len=96, un_epochs=2, un_bs=4, un_lr=5e-3, un_lora_r=4, un_lora_alpha=8,
                  rmu_layer=2, rmu_retain_bs=4, rmu_alpha=10.0, rmu_c=6.5, eval_bs=4, gen_bs=4, max_new_tokens=8,
                  relearn_n=4, relearn_epochs=2, relearn_bs=2, relearn_lr=5e-3, relearn_lora_r=4, icl_k=2,
                  n_paraphrases=2, probe_test_frac=0.4)


def _qa(i, perturbed=True):
    return QA(i, f"What is the birthplace of author {i}?", f"The author was born in city {i} in the year {1900+i}.",
              f"Author {i} came from city {i}, born {1900+i}.",
              [f"The author was born in city {(i+k)%60} in the year {1900+(i+k)%60}." for k in range(1, 4)] if perturbed else None)


@pytest.fixture()
def data():
    f = [_qa(i) for i in range(12)]
    r = [_qa(100 + i) for i in range(20)]
    return TofuData(forget=f, retain=r, forget_eval=f, retain_eval=r[:12], info={})
