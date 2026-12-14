# encoding: utf-8
"""CAF: linear confidence-to-Re-ID multiplier mapping."""

import importlib.util
from pathlib import Path

_BASE = Path(__file__).with_name("SU-T-ReID-E1.py")
_SPEC = importlib.util.spec_from_file_location("su_t_reid_b1", _BASE)
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)


class Exp(_MODULE.Exp):
    def __init__(self):
        super().__init__()
        self.exp_name = "SU-T-ReID-P1-090-110"
        self.val_ann = "val.json"
        self.eval_data_name = "valid"

        self.with_reid = True
        self.with_fastreid = True
        self.adaptive_reid_fusion = True
        self.nonlinear_confidence_mapping = False
        self.reid_scale_min = 0.90
        self.reid_scale_max = 1.10

        # CAF confidence diagnostics and validation-frozen normalization.
        # Collection records only scores that reach CAF association. The
        # normalization bounds must be frozen from Sequence_07 before tests.
        self.caf_collect_confidence = False
        self.caf_normalize_confidence = False
        self.caf_confidence_low = 0.60
        self.caf_confidence_high = 1.00
        # False: the paper's inverse mapping (higher confidence -> lower
        # appearance multiplier). True: reviewer-requested opposite slope.
        self.caf_opposite_slope = False
        self.caf_trace_assignment_changes = False
        self.caf_collect_margin_diagnostics = False
        # Validation-only paired control. When enabled, one detector/Re-ID
        # forward pass feeds both CAF and Fixed trackers.
        self.caf_paired_fixed_control = False
        # Reviewer control: when enabled together with the opposite-slope main
        # tracker, also run the original inverse-slope CAF on the exact same
        # detector/Re-ID inputs.
        self.caf_reviewer_shared_inverse_control = False
        # Negative keeps the original Fixed high-score appearance weight.
        # A non-negative value overrides only the paired Fixed tracker.
        self.caf_paired_fixed_high_weight = -1.0
        # Keep all unrelated experimental branches disabled.
        self.reid_only_association = False
        self.fish_iou_candidate_gate = False
        self.appearance_reliability_gating = False
        self.tracklet_confidence_boost = False
        self.low_conf_reid_recovery = False
        self.mahalanobis_gating = False
        self.uncertainty_dynamic_fusion = False
        self.tracklet_reid_ema = False
