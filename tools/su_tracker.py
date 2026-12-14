import os
import sys
PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), os.pardir)
)
sys.path.insert(0, PROJECT_ROOT)

# Always resolve project-local YOLOX, trackers and utils before any installed copy.
"""PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)"""

from loguru import logger

import torch
import torch.backends.cudnn as cudnn
from torch.nn.parallel import DistributedDataParallel as DDP

from yolox.core import launch
from yolox.exp import get_exp
from yolox.utils import configure_nccl, fuse_model, get_local_rank, get_model_info, setup_logger
from yolox.evaluators import MOTEvaluator

from utils.args import make_parser, args_merge_params_form_exp
import random
import warnings
import glob
import json
import motmetrics as mm
import numpy as np
from collections import OrderedDict
from pathlib import Path


def save_caf_diagnostics(args, file_name, rank):
    """Persist confidence samples that actually reached CAF association."""
    collect_confidence = getattr(args, "caf_collect_confidence", False)
    trace_assignments = getattr(args, "caf_trace_assignment_changes", False)
    collect_margins = getattr(args, "caf_collect_margin_diagnostics", False)
    if rank != 0 or not (collect_confidence or trace_assignments or collect_margins):
        return

    confidence_chunks = getattr(args, "_caf_confidence_samples", [])
    if confidence_chunks:
        confidence = np.concatenate(confidence_chunks).astype(np.float64, copy=False)
    else:
        confidence = np.empty((0,), dtype=np.float64)

    scale_chunks = getattr(args, "_caf_scale_samples", [])
    if scale_chunks:
        scale = np.concatenate(scale_chunks).astype(np.float64, copy=False)
    else:
        scale = np.empty((0,), dtype=np.float64)

    output_dir = Path(file_name)
    output_dir.mkdir(parents=True, exist_ok=True)
    confidence_path = output_dir / "caf_confidence_samples.npy"
    scale_path = output_dir / "caf_scale_samples.npy"
    summary_path = output_dir / "caf_confidence_summary.txt"

    if collect_confidence:
        np.save(confidence_path, confidence)
        np.save(scale_path, scale)

    def describe(values):
        if values.size == 0:
            return "count=0"
        p5, median, p95 = np.percentile(values, [5, 50, 95])
        return (
            "count={} min={:.9f} p5={:.9f} median={:.9f} "
            "p95={:.9f} max={:.9f}"
        ).format(
            values.size,
            float(values.min()),
            float(p5),
            float(median),
            float(p95),
            float(values.max()),
        )

    confidence_summary = describe(confidence)
    scale_summary = describe(scale)
    if collect_confidence:
        summary_path.write_text(
            "confidence " + confidence_summary + "\n"
            "reid_scale " + scale_summary + "\n",
            encoding="utf-8",
        )
        logger.info("[DCAF] saved confidence samples to {}", confidence_path)
        logger.info("[DCAF] final confidence summary: {}", confidence_summary)
        logger.info("[DCAF] final ReID-scale summary: {}", scale_summary)

    if trace_assignments:
        stats = dict(getattr(args, "_caf_assignment_stats", {}))
        cost_entries = int(stats.get("cost_entries", 0))
        stats["mean_abs_cost_delta"] = (
            float(stats.get("sum_abs_cost_delta", 0.0)) / cost_entries
            if cost_entries else 0.0
        )
        assignment_path = output_dir / "caf_assignment_summary.json"
        assignment_path.write_text(
            json.dumps(stats, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        logger.info("[DCAF-AUDIT] final assignment summary: {}", stats)
        logger.info("[DCAF-AUDIT] saved assignment audit to {}", assignment_path)

    if collect_margins:
        margin_path = output_dir / "caf_margin_records.jsonl"
        margin_records = getattr(args, "_caf_margin_records", [])
        with margin_path.open("w", encoding="utf-8") as handle:
            for record in margin_records:
                handle.write(json.dumps(record, allow_nan=True) + "\n")
        logger.info(
            "[DCAF-MARGIN] saved {} association records to {}",
            len(margin_records), margin_path,
        )


def compare_dataframes(gts, ts):
    accs = []
    names = []
    for k, tsacc in ts.items():
        if k in gts:
            logger.info('Comparing {}...'.format(k))
            accs.append(mm.utils.compare_to_groundtruth(gts[k], tsacc, 'iou', distth=0.5))
            names.append(k)
        else:
            logger.warning('No ground truth for {}, skipping.'.format(k))

    return accs, names


@logger.catch
def main(exp, args, num_gpu):
    if args.seed is not None:
        random.seed(args.seed)
        torch.manual_seed(args.seed)
        cudnn.deterministic = True
        warnings.warn(
            "You have chosen to seed testing. This will turn on the CUDNN deterministic setting, "
        )

    is_distributed = num_gpu > 1

    # set environment variables for distributed training
    cudnn.benchmark = True
    rank = args.local_rank
    file_name = os.path.join(exp.output_dir, args.expn)
    if rank == 0:
        os.makedirs(file_name, exist_ok=True)

    result_dir = "{}_test".format(args.expn) + \
                 "_EGWeightHigh" + str(args.EG_weight_high_score) + \
                 "_EGWeightLow" + str(args.EG_weight_low_score) + \
                 "_WithLongTermReIDCorrection" + str(args.with_longterm_reid_correction) + \
                 "_LongTermReIDCorrectionThresh" + str(args.longterm_reid_correction_thresh) + \
                 "_LongTermReIDCorrectionThreshLow" + str(args.longterm_reid_correction_thresh_low) + \
                 "_IoUThresh" + str(args.iou_thresh) + \
                 "_ScoreDifInterval" + str(args.TCM_first_step_weight) + \
                 "_SecScoreDifInterval" + str(args.TCM_byte_step_weight) \
        if args.test else \
        "{}_val".format(args.expn) + \
        "_EGWeightHigh" + str(args.EG_weight_high_score) + \
        "_EGWeightLow" + str(args.EG_weight_low_score) + \
        "_WithLongTermReIDCorrection" + str(args.with_longterm_reid_correction) + \
        "_LongTermReIDCorrectionThresh" + str(args.longterm_reid_correction_thresh) + \
        "_LongTermReIDCorrectionThreshLow" + str(args.longterm_reid_correction_thresh_low) + \
        "_IoUThresh" + str(args.iou_thresh) + \
        "_ScoreDifInterval" + str(args.TCM_first_step_weight) + \
        "_SecScoreDifInterval" + str(args.TCM_byte_step_weight)
    results_folder = os.path.join(file_name, result_dir)
    os.makedirs(results_folder, exist_ok=True)
    setup_logger(file_name, distributed_rank=rank, filename="val_log.txt", mode="a")
    logger.info("Args: {}".format(args))

    if args.conf is not None:
        exp.test_conf = args.conf
    if args.nms is not None:
        exp.nmsthre = args.nms
    if args.tsize is not None:
        exp.test_size = (args.tsize, args.tsize)

    model = exp.get_model()
    logger.info("Model Summary: {}".format(get_model_info(model, exp.test_size)))

    val_loader = exp.get_eval_loader(args.batch_size, is_distributed, args.test, run_tracking=True)
    evaluator = MOTEvaluator(
        args=args,
        dataloader=val_loader,
        img_size=exp.test_size,
        confthre=exp.test_conf,
        nmsthre=exp.nmsthre,
        num_classes=exp.num_classes,
    )

    torch.cuda.set_device(rank)
    model.cuda(rank)
    model.eval()

    if not args.speed and not args.trt:
        if args.ckpt is None:
            ckpt_file = os.path.join(file_name, "best_ckpt.pth.tar")
        else:
            ckpt_file = args.ckpt
        logger.info("loading checkpoint")
        loc = "cuda:{}".format(rank)
        ckpt = torch.load(ckpt_file, map_location=loc)
        # load the model state dict
        model.load_state_dict(ckpt["model"])
        logger.info("loaded checkpoint done.")

    if is_distributed:
        model = DDP(model, device_ids=[rank])

    if args.fuse:
        logger.info("\tFusing model...")
        model = fuse_model(model)

    if args.trt:
        assert (
                not args.fuse and not is_distributed and args.batch_size == 1
        ), "TensorRT model is not support model fusing and distributed inferencing!"
        trt_file = os.path.join(file_name, "model_trt.pth")
        assert os.path.exists(
            trt_file
        ), "TensorRT model is not found!\n Run tools/trt.py first!"
        model.head.decode_in_inference = False
        decoder = model.head.decode_outputs
    else:
        trt_file = None
        decoder = None

    # start tracking
    if not args.with_reid:
        *_, summary = evaluator.evaluate_su_t(
            args, model, is_distributed, args.fp16, trt_file, decoder, exp.test_size, results_folder
        )
    else:
        *_, summary = evaluator.evaluate_su_t_reid(
            args, model, is_distributed, args.fp16, trt_file, decoder, exp.test_size, results_folder
        )

    save_caf_diagnostics(args, file_name, rank)

    if args.test:
        # we skip evaluation for inference on test set
        return

    logger.info("\n" + summary)

    logger.info('Completed')


if __name__ == "__main__":
    args = make_parser().parse_args()
    cli_ckpt = args.ckpt
    exp = get_exp(args.exp_file, args.name)
    exp.merge(args.opts)
    args_merge_params_form_exp(args, exp)
    print(
        "Association options before launch: adaptive={}, boost={}, beta={}, max_gain={}, "
        "support={}, fish_weight={}, appearance_gate={}, margin_tau={}, "
        "appearance_min_scale={}, fish_gate={}, fish_gate_threshold={}, "
        "reid_only={}, nonlinear_mapping={}, gamma={}, "
        "reid_scale_min={}, reid_scale_max={}, collect_confidence={}, "
        "normalize_confidence={}, confidence_low={}, confidence_high={}, "
        "trace_assignment_changes={}, collect_margin_diagnostics={}, "
        "opposite_slope={}, paired_fixed_high_weight={}, "
        "reviewer_shared_inverse={}".format(
            getattr(args, "adaptive_reid_fusion", None),
            getattr(args, "tracklet_confidence_boost", None),
            getattr(args, "conf_boost_beta", None),
            getattr(args, "conf_boost_max_gain", None),
            getattr(args, "conf_boost_min_support", None),
            getattr(args, "conf_boost_fish_weight", None),
            getattr(args, "appearance_reliability_gating", None),
            getattr(args, "appearance_margin_tau", None),
            getattr(args, "appearance_min_scale", None),
            getattr(args, "fish_iou_candidate_gate", None),
            getattr(args, "fish_iou_gate_threshold", None),
            getattr(args, "reid_only_association", None),
            getattr(args, "nonlinear_confidence_mapping", None),
            getattr(args, "confidence_mapping_gamma", None),
            getattr(args, "reid_scale_min", None),
            getattr(args, "reid_scale_max", None),
            getattr(args, "caf_collect_confidence", None),
            getattr(args, "caf_normalize_confidence", None),
            getattr(args, "caf_confidence_low", None),
            getattr(args, "caf_confidence_high", None),
            getattr(args, "caf_trace_assignment_changes", None),
            getattr(args, "caf_collect_margin_diagnostics", None),
            getattr(args, "caf_opposite_slope", None),
            getattr(args, "caf_paired_fixed_high_weight", None),
            getattr(args, "caf_reviewer_shared_inverse_control", None),
        )
    )
    if cli_ckpt is not None:
        args.ckpt = cli_ckpt

    if not args.expn:
        args.expn = exp.exp_name
    num_gpu = torch.cuda.device_count() if args.devices is None else args.devices
    assert num_gpu <= torch.cuda.device_count()

    launch(
        main,
        num_gpu,
        args.num_machines,
        args.machine_rank,
        backend=args.dist_backend,
        dist_url=args.dist_url,
        args=(exp, args, num_gpu),
    )
