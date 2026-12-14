# encoding: utf-8
"""S2: strong scale augmentation range."""

import importlib.util
from pathlib import Path


_BASE = Path(__file__).with_name("SU-T-ReID-E1.py")
_SPEC = importlib.util.spec_from_file_location("su_t_reid_e1", _BASE)
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)


class Exp(_MODULE.Exp):
    def __init__(self):
        super().__init__()

        self.exp_name = "SU-T-ReID-Scale-S2"

        # 保持第二阶段确定的尺度增强概率
        self.scale_aware_probability = 0.60
        self.scale_aware_zoom_in_probability = 0.50

        # S1：弱尺度扰动
        self.scale_aware_zoom_in = (1.10, 1.30)
        self.scale_aware_zoom_out = (0.75, 0.90)

        # 保持 E1 的其余增强设置
        self.underwater_color_probability = 0.20
        self.underwater_blur_probability = 0.15