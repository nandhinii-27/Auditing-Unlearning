import json, os, platform, random, time
import numpy as np
import torch


def set_seed(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def use_amp() -> bool:
    return torch.cuda.is_available()


def autocast():
    """fp16 autocast on CUDA (T4 has no bf16); disabled on CPU so tests run in fp32."""
    return torch.autocast("cuda", dtype=torch.float16, enabled=use_amp())


class GPUTimer:
    """Wall-clock time with CUDA synchronisation + peak allocated GPU memory."""

    def __init__(self, name: str = ""):
        self.name, self.seconds, self.peak_mem_gb = name, 0.0, 0.0

    def __enter__(self):
        if torch.cuda.is_available():
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            self.peak_mem_gb = torch.cuda.max_memory_allocated() / 1024 ** 3
        self.seconds = time.perf_counter() - self._t0
        return False

    def as_dict(self) -> dict:
        return {"seconds": self.seconds, "peak_mem_gb": self.peak_mem_gb,
                "device": gpu_name()}


def gpu_name() -> str:
    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"


def _default(o):
    if isinstance(o, (np.integer,)): return int(o)
    if isinstance(o, (np.floating,)): return float(o)
    if isinstance(o, np.ndarray): return o.tolist()
    if isinstance(o, np.bool_): return bool(o)
    raise TypeError(f"not serialisable: {type(o)}")


def save_json(obj, path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, default=_default)


def load_json(path: str):
    with open(path) as f:
        return json.load(f)


def env_info() -> dict:
    import transformers, peft, sklearn
    return {"python": platform.python_version(), "torch": torch.__version__,
            "transformers": transformers.__version__, "peft": peft.__version__,
            "sklearn": sklearn.__version__, "device": gpu_name()}


def free_memory() -> None:
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def gpu_mem_str(tag: str = "") -> str:
    """One-line GPU memory report (used for monitoring between stages)."""
    if not torch.cuda.is_available():
        return f"[{tag}] no CUDA device"
    free, total = torch.cuda.mem_get_info()
    return (f"[{tag}] GPU {gpu_name()}: allocated {torch.cuda.memory_allocated()/2**30:.2f} GB, "
            f"reserved {torch.cuda.memory_reserved()/2**30:.2f} GB, free {free/2**30:.2f} / {total/2**30:.2f} GB")
