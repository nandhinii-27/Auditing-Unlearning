"""Model/tokenizer loading, LoRA/QLoRA helpers, checkpoint integrity and the checkpoint registry.

Checkpoint layout (all under cfg.root/checkpoints):
  reference/            merged fp16 model fine-tuned on Forget10+Retain90         (+ COMPLETE.json)
  retain/               merged fp16 model fine-tuned on Retain90 only             (+ COMPLETE.json)
  unlearned/<name>/     LoRA adapter + meta.json + COMPLETE.json; bound to the exact reference
                        checkpoint (sha256 fingerprint) it was trained from
  relearned/<name>/     LoRA adapters produced by the relearning attack (not used for discovery)
  _inprogress/<name>/   resumable training state (deleted when training completes)

A checkpoint counts as COMPLETE only if COMPLETE.json exists, every file listed in it is present with
the recorded byte size, and at least one weight file is listed. COMPLETE.json is written *last*, after the
files were staged locally and copied (atomically renamed) to the destination.
"""
from __future__ import annotations
import hashlib, os, shutil
from dataclasses import dataclass, field
import torch

from .utils import load_json, save_json

ALL_LINEAR = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
MARKER = "COMPLETE.json"
_WEIGHT_EXT = (".safetensors", ".bin")


# ------------------------------------------------------------------- tokenizer / model
def load_tokenizer(path_or_id: str):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path_or_id)
    if tok.pad_token is None:
        pad = tok.convert_tokens_to_ids("<|finetune_right_pad_id|>")
        if isinstance(pad, int) and pad != tok.unk_token_id and pad >= 0:
            tok.pad_token = "<|finetune_right_pad_id|>"
        else:
            tok.pad_token = tok.eos_token
    tok.padding_side = "left"          # used only by generation; training pads manually (right)
    return tok


def load_base(path_or_id: str, quantize_4bit: bool = False, dtype=torch.float16):
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    kw = {}
    if torch.cuda.is_available():
        kw["device_map"] = {"": 0}
    if quantize_4bit:
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16)
    if not torch.cuda.is_available():
        dtype = torch.float32
    try:
        model = AutoModelForCausalLM.from_pretrained(path_or_id, dtype=dtype, **kw)       # transformers >=4.56 / 5.x
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(path_or_id, torch_dtype=dtype, **kw)  # older versions
    model.config.use_cache = True
    return model


def add_lora(model, r: int, alpha: int, targets=ALL_LINEAR, layers=None, dropout: float = 0.0):
    from peft import LoraConfig, get_peft_model
    cfg = LoraConfig(r=r, lora_alpha=alpha, lora_dropout=dropout, target_modules=list(targets),
                     layers_to_transform=layers, bias="none", task_type="CAUSAL_LM")
    model = get_peft_model(model, cfg)
    for p in model.parameters():          # fp16 GradScaler cannot unscale fp16 grads: keep trainables in fp32
        if p.requires_grad and p.dtype != torch.float32:
            p.data = p.data.float()
    return model


# -------------------------------------------------------------------- integrity layer
def _weight_files(path):
    return sorted(f for f in os.listdir(path) if f.endswith(_WEIGHT_EXT))


def _sha256_files(path, files):
    h = hashlib.sha256()
    for f in files:
        h.update(f.encode())
        with open(os.path.join(path, f), "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 24), b""):
                h.update(chunk)
    return h.hexdigest()


def _cfg_name(kind):
    return "adapter_config.json" if kind == "adapter" else "config.json"


def write_marker(path: str, kind: str, extra: dict | None = None) -> dict:
    """kind: 'model' (full weights) or 'adapter'. Call AFTER all other files are written."""
    wf = _weight_files(path)
    cn = _cfg_name(kind)
    if not wf or not os.path.exists(os.path.join(path, cn)):
        raise FileNotFoundError(f"cannot mark {path} complete: weights={wf}, {cn} exists={os.path.exists(os.path.join(path, cn))}")
    m = {"kind": kind, "files": {f: os.path.getsize(os.path.join(path, f)) for f in wf + [cn]},
         "fingerprint": _sha256_files(path, wf), **(extra or {})}
    save_json(m, os.path.join(path, MARKER))
    return m


def check_complete(path: str, kind: str):
    """-> (ok, reason). Never trusts config.json alone."""
    if not os.path.isdir(path):
        return False, "directory does not exist"
    mp = os.path.join(path, MARKER)
    if not os.path.exists(mp):
        return False, f"no {MARKER}: the save/training never finished (found: {sorted(os.listdir(path))[:6]})"
    try:
        m = load_json(mp)
    except Exception as e:
        return False, f"unreadable {MARKER}: {e}"
    if m.get("kind") != kind:
        return False, f"marker kind '{m.get('kind')}' != expected '{kind}'"
    if not any(f.endswith(_WEIGHT_EXT) for f in m.get("files", {})):
        return False, "marker lists no weight file"
    for f, size in m["files"].items():
        fp = os.path.join(path, f)
        if not os.path.exists(fp):
            return False, f"missing file {f}"
        if os.path.getsize(fp) != size:
            return False, f"{f} has {os.path.getsize(fp)} bytes, expected {size} (truncated copy?)"
    if kind == "adapter" and not os.path.exists(os.path.join(path, "meta.json")):
        return False, "missing meta.json"
    return True, "ok"


def publish_checkpoint(src: str, dst: str, kind: str) -> None:
    """Copy a locally staged, already-marked checkpoint to `dst` (e.g. Drive) so that `dst` either appears
    complete or not at all: copy -> verify sizes -> atomic rename."""
    tmp = dst.rstrip("/") + ".partial"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
    shutil.copytree(src, tmp)
    ok, why = check_complete(tmp, kind)
    if not ok:
        shutil.rmtree(tmp, ignore_errors=True)
        raise IOError(f"checkpoint copy to {dst} failed verification: {why}")
    shutil.rmtree(dst, ignore_errors=True)
    os.rename(tmp, dst)


def workdir(cfg, *parts) -> str:
    base = cfg.scratch_dir or cfg.ckpt_dir("_work")
    d = os.path.join(base, "work", *parts) if cfg.scratch_dir else os.path.join(base, *parts)
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d, exist_ok=True)
    return d


def localize(cfg, path: str) -> str:
    """Copy a complete full-model checkpoint to fast local disk once (keyed by its fingerprint) so the many
    model loads in the audit do not each re-read 2.5 GB from Drive. No-op if scratch_dir is unset."""
    if not cfg.scratch_dir:
        return path
    fp = load_json(os.path.join(path, MARKER))["fingerprint"][:20]
    dst = os.path.join(cfg.scratch_dir, "ckpt_cache", fp)
    if check_complete(dst, "model")[0]:
        return dst
    tmp = dst + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True); shutil.rmtree(dst, ignore_errors=True)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copytree(path, tmp); os.rename(tmp, dst)
    ok, why = check_complete(dst, "model")
    if not ok:
        raise IOError(f"local cache copy invalid: {why}")
    return dst


# ----------------------------------------------------------------------------- registry
@dataclass
class ModelSpec:
    name: str
    kind: str                    # base | reference | retain | unlearned
    path: str
    base_path: str | None = None
    meta: dict = field(default_factory=dict)
    fingerprint: str | None = None
    base_fingerprint: str | None = None


def _scan(cfg):
    rows, specs, ref_fp = [], {}, None
    for n in ("reference", "retain"):
        p = cfg.ckpt_dir(n)
        if not os.path.exists(p):
            rows.append({"name": n, "kind": n, "status": "missing", "reason": "not trained yet"}); continue
        ok, why = check_complete(p, "model")
        rows.append({"name": n, "kind": n, "status": "complete" if ok else "INCOMPLETE", "reason": why})
        if ok:
            fp = load_json(os.path.join(p, MARKER))["fingerprint"]
            specs[n] = ModelSpec(n, n, p, fingerprint=fp)
            if n == "reference":
                ref_fp = fp
    udir = cfg.ckpt_dir("unlearned")
    for n in (sorted(os.listdir(udir)) if os.path.isdir(udir) else []):
        p = os.path.join(udir, n)
        if n.endswith((".partial", ".tmp")) or not os.path.isdir(p):
            continue
        ok, why = check_complete(p, "adapter")
        if ok:
            marker, meta = load_json(os.path.join(p, MARKER)), load_json(os.path.join(p, "meta.json"))
            bfp = meta.get("base_fingerprint")
            if ref_fp is None:
                ok, why = False, "reference checkpoint missing/incomplete"
            elif bfp != ref_fp:
                ok, why = False, ("adapter was trained on a DIFFERENT reference checkpoint "
                                  f"(adapter base {str(bfp)[:10]}…, current reference {ref_fp[:10]}…); will not be used")
        rows.append({"name": n, "kind": "unlearned", "status": "complete" if ok else "INCOMPLETE/INCOMPATIBLE", "reason": why})
        if ok:
            fp = hashlib.sha256((marker["fingerprint"] + ":" + bfp).encode()).hexdigest()
            specs[n] = ModelSpec(n, "unlearned", p, cfg.ckpt_dir("reference"), meta, fp, bfp)
    return rows, specs


def discover_models(cfg) -> dict:
    """Only complete, mutually compatible checkpoints are returned."""
    return _scan(cfg)[1]


def diagnose_checkpoints(cfg) -> list:
    """One row per checkpoint with status and the reason it is (not) usable."""
    return _scan(cfg)[0]


def load_model(spec: ModelSpec, cfg, merged: bool = True):
    """Load a model for evaluation/attacks (always verifies the checkpoint first). Unlearned adapters are
    merged into the exact reference weights they were trained on."""
    if spec.kind == "base":
        return load_base(cfg.model_id).eval()
    kind = "adapter" if spec.kind == "unlearned" else "model"
    ok, why = check_complete(spec.path, kind)
    if not ok:
        raise RuntimeError(f"Checkpoint '{spec.name}' is not usable: {why}")
    if spec.kind in ("reference", "retain"):
        return load_base(localize(cfg, spec.path)).eval()
    ok, why = check_complete(spec.base_path, "model")
    if not ok:
        raise RuntimeError(f"Reference checkpoint for adapter '{spec.name}' is not usable: {why}")
    cur = load_json(os.path.join(spec.base_path, MARKER))["fingerprint"]
    if cur != spec.base_fingerprint:
        raise RuntimeError(f"Adapter '{spec.name}' was trained on a different reference checkpoint; refusing to load it.")
    from peft import PeftModel
    model = PeftModel.from_pretrained(load_base(localize(cfg, spec.base_path)), spec.path, is_trainable=not merged)
    if merged:
        model = model.merge_and_unload()
    return model.eval()
