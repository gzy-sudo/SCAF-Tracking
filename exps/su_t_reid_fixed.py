# encoding: utf-8
"""Fixed SU-T fusion control using the SCA detector checkpoints."""

import importlib.util
from pathlib import Path


_BASE = Path(__file__).with_name("SU-T-ReID-E1.py")
_SPEC = importlib.util.spec_from_file_location("su_t_reid_e1", _BASE)
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)


class Exp(_MODULE.Exp):
    def __init__(self):
        super().__init__()
        self.exp_name = "SU-T-ReID-Fixed"
        self.val_ann = "val.json"
        self.eval_data_name = "valid"

        self.with_reid = True
        self.with_fastreid = True
        self.adaptive_reid_fusion = False

        # Disable unrelated experimental branches.
        self.reid_only_association = False
        self.fish_iou_candidate_gate = False
        self.appearance_reliability_gating = False
        self.tracklet_confidence_boost = False
        self.low_conf_reid_recovery = False
        self.mahalanobis_gating = False
        self.uncertainty_dynamic_fusion = False
        self.tracklet_reid_ema = False
