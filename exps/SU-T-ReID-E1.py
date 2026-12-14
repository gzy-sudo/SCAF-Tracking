# encoding: utf-8
"""E1: E0 + fish scale-aware dynamic augmentation only.

The model, detector loss, SU-T/ReID tracker parameters, split, and evaluation
configuration are inherited from SU-T-ReID.py. Only the training augmentation
parameters added below differ from E0.
"""

import os
import random
import torch
import torch.distributed as dist

from yolox.exp import Exp as MyExp
from yolox.data import get_yolox_datadir


class Exp(MyExp):
    def __init__(self):
        super(Exp, self).__init__()
        self.num_classes = 1
        self.depth = 1.33
        self.width = 1.25
        self.exp_name = os.path.split(os.path.realpath(__file__))[1].split(".")[0]
        self.train_ann = "train.json"
        self.val_ann = "valid.json"
        self.input_size = (800, 1440)
        self.test_size = (800, 1440)
        self.random_size = (18, 32)
        self.max_epoch = 80
        self.print_interval = 20
        self.eval_interval = 5
        self.test_conf = 0.1
        self.nmsthre = 0.7
        self.no_aug_epochs = 10
        self.basic_lr_per_img = 0.001 / 64.0
        self.warmup_epochs = 1

        # E1-only Module A. These values are deliberately conservative because
        # E0 already uses YOLOX Mosaic, MixUp, and random perspective scaling.
        self.scale_aware_probability = 0.60
        self.scale_aware_zoom_in_probability = 0.50
        self.scale_aware_zoom_in = (1.10, 1.30)
        self.scale_aware_zoom_out = (0.75, 0.90)
        self.underwater_color_probability = 0
        self.underwater_blur_probability = 0.15

        # Tracking parameters are retained verbatim from E0 for later tracking evaluation.
        self.ckpt = os.environ.get(
            "SUT_DETECTOR_CHECKPOINT", "pretrained/Checkpoint.pth.tar"
        )
        self.use_byte = True
        self.dataset = "mft25"
        self.inertia = 0.05
        self.iou_thresh = 0.25
        self.asso = "fishiou"
        self.TCM_first_step = True
        self.TCM_byte_step = True
        self.TCM_first_step_weight = 1.0
        self.TCM_byte_step_weight = 1.0
        self.with_reid = True
        self.with_fastreid = True
        self.EG_weight_high_score = 1.3
        self.EG_weight_low_score = 1.2
        self.fast_reid_config = "fast_reid/configs/SBS_S101.yml"
        self.fast_reid_weights = os.environ.get(
            "SUT_REID_CHECKPOINT", "pretrained/ReID-Checkpoint.pth"
        )
        self.with_longterm_reid_correction = True
        self.longterm_reid_correction_thresh = 0.4
        self.longterm_reid_correction_thresh_low = 0.4

    def get_data_loader(self, batch_size, is_distributed, no_aug=False, **kwargs):
        from yolox.data import (
            MOTDataset,
            TrainTransform,
            YoloBatchSampler,
            DataLoader,
            InfiniteSampler,
            MosaicDetection,
        )

        dataset = MOTDataset(
            #data_dir=os.path.join(get_yolox_datadir(), "mft25"),
            data_dir=getattr(
                self,
                "data_dir",
                os.path.join(get_yolox_datadir(), "mft25"),
            ),
            json_file=self.train_ann,
            name="",
            img_size=self.input_size,
            preproc=TrainTransform(
                rgb_means=(0.485, 0.456, 0.406),
                std=(0.229, 0.224, 0.225),
                max_labels=500,
            ),
        )
        dataset = MosaicDetection(
            dataset,
            mosaic=not no_aug,
            img_size=self.input_size,
            preproc=TrainTransform(
                rgb_means=(0.485, 0.456, 0.406),
                std=(0.229, 0.224, 0.225),
                max_labels=1000,
            ),
            degrees=self.degrees,
            translate=self.translate,
            scale=self.scale,
            shear=self.shear,
            perspective=self.perspective,
            enable_mixup=self.enable_mixup,
            scale_aware_probability=self.scale_aware_probability,
            scale_aware_zoom_in_probability=self.scale_aware_zoom_in_probability,
            scale_aware_zoom_in=self.scale_aware_zoom_in,
            scale_aware_zoom_out=self.scale_aware_zoom_out,
            underwater_color_probability=self.underwater_color_probability,
            underwater_blur_probability=self.underwater_blur_probability,
        )
        self.dataset = dataset

        if is_distributed:
            batch_size = batch_size // dist.get_world_size()
        sampler = InfiniteSampler(len(self.dataset), seed=self.seed if self.seed else 0)
        batch_sampler = YoloBatchSampler(
            sampler=sampler,
            batch_size=batch_size,
            drop_last=False,
            input_dimension=self.input_size,
            mosaic=not no_aug,
        )
        dataloader_kwargs = {"num_workers": self.data_num_workers, "pin_memory": True}
        dataloader_kwargs["batch_sampler"] = batch_sampler
        return DataLoader(self.dataset, **dataloader_kwargs)

    def get_eval_loader(self, batch_size, is_distributed, testdev=False, run_tracking=False, **kwargs):
        from yolox.data import MOTDataset, ValTransform

        """valdataset = MOTDataset(
            data_dir=os.path.join(get_yolox_datadir(), "mft25"),
            json_file=self.val_ann,
            img_size=self.test_size,
            name="valid","""
        valdataset = MOTDataset(
            data_dir=getattr(
                self,
                "data_dir",
                os.path.join(get_yolox_datadir(), "mft25"),
            ),
            json_file=self.val_ann,
            img_size=self.test_size,
            name=getattr(self, "eval_data_name", "test"),
            preproc=ValTransform(
                rgb_means=(0.485, 0.456, 0.406),
                std=(0.229, 0.224, 0.225),
            ),
            run_tracking=run_tracking,
        )
        if is_distributed:
            batch_size = batch_size // dist.get_world_size()
            sampler = torch.utils.data.distributed.DistributedSampler(valdataset, shuffle=False)
        else:
            sampler = torch.utils.data.SequentialSampler(valdataset)
        return torch.utils.data.DataLoader(
            valdataset,
            batch_size=batch_size,
            num_workers=self.data_num_workers,
            pin_memory=True,
            sampler=sampler,
        )

    def get_evaluator(self, batch_size, is_distributed, testdev=False):
        from yolox.evaluators import COCOEvaluator

        return COCOEvaluator(
            dataloader=self.get_eval_loader(batch_size, is_distributed, testdev=testdev, run_tracking=False),
            img_size=self.test_size,
            confthre=self.test_conf,
            nmsthre=self.nmsthre,
            num_classes=self.num_classes,
            testdev=testdev,
        )
