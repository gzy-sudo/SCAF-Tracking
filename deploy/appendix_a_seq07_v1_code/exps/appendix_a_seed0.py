# encoding: utf-8
"""Appendix A rerun config: original C0/SCA with an actual integer seed 0."""

import importlib.util
from pathlib import Path


REPO = Path(__file__).resolve().parents[3]
BASE = REPO / "exps" / "su_t_reid_c0.py"
SPEC = importlib.util.spec_from_file_location("appendix_a_c0_base", BASE)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class Exp(MODULE.Exp):
    def __init__(self):
        super().__init__()
        self.seed = 0
        self.exp_name = "Appendix-A-Seed0"
        # E1 inherits historical SU-T_A paths and ``valid.json``.  The rerun
        # must evaluate the SU-T_B validation split used by Appendix A.
        self.data_dir = str(REPO / "datasets" / "mft25")
        self.val_ann = "val.json"
        self.eval_data_name = "valid"
