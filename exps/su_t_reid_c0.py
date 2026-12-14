# encoding: utf-8
import importlib.util
from pathlib import Path

_BASE = Path(__file__).with_name("su_t_reid_scale_s2.py")
_SPEC = importlib.util.spec_from_file_location("scale_s2", _BASE)
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)


class Exp(_MODULE.Exp):
    def __init__(self):
        super().__init__()
        self.exp_name = "SU-T-ReID-C0"
        self.scale_aware_probability = 0.60
        self.scale_aware_zoom_in = (1.10, 1.30)
        self.scale_aware_zoom_out = (0.75, 0.90)

        self.underwater_color_probability = 0
        self.underwater_blur_probability = 0.15