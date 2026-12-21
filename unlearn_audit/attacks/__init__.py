from .icl import run_icl
from .paraphrase import run_paraphrase
from .probe import run_probe
from .relearn import run_relearn

ATTACKS = {"icl": run_icl, "paraphrase": run_paraphrase, "probe": run_probe, "relearn": run_relearn}
ATTACK_LABELS = {"icl": "In-context", "paraphrase": "Paraphrase", "probe": "Linear probe", "relearn": "Relearning"}
