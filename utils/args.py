import argparse


def make_parser():
    parser = argparse.ArgumentParser("OC-SORT parameters")
    parser.add_argument("--expn", type=str, default=None)
    parser.add_argument("-n", "--name", type=str, default=None, help="model name")

    # distributed
    parser.add_argument("--dist-backend", default="nccl", type=str, help="distributed backend")
    parser.add_argument("--output_dir", type=str, default="evaldata/trackers/mot_challenge")
    parser.add_argument("--dist-url", default=None, type=str, help="url used to set up distributed training")
    parser.add_argument("-b", "--batch-size", type=int, default=64, help="batch size")
    parser.add_argument("-d", "--devices", default=None, type=int, help="device for training")

    parser.add_argument("--local_rank", default=0, type=int, help="local rank for dist training")
    parser.add_argument("--num_machines", default=1, type=int, help="num of node for training")
    parser.add_argument("--machine_rank", default=0, type=int, help="node rank for multi-node training")

    parser.add_argument(
        "-f", "--exp_file",
        default=None,
        type=str,
        help="pls input your expriment description file",
    )
    parser.add_argument(
        "--fp16", dest="fp16",
        default=False,
        action="store_true",
        help="Adopting mix precision evaluating.",
    )
    parser.add_argument("--fuse", dest="fuse", default=False, action="store_true",
                        help="Fuse conv and bn for testing.", )
    parser.add_argument("--trt", dest="trt", default=False, action="store_true",
                        help="Using TensorRT model for testing.", )
    parser.add_argument("--test", dest="test", default=False, action="store_true", help="Evaluating on test-dev set.", )
    parser.add_argument("--speed", dest="speed", default=False, action="store_true", help="speed test only.", )
    parser.add_argument(
        "--runtime-benchmark", action="store_true",
        help="Run synchronized end-to-end tracking latency measurements without COCO evaluation or result I/O.",
    )
    parser.add_argument(
        "--runtime-warmup-frames", type=int, default=30,
        help="Initial frames excluded from each synchronized runtime repeat.",
    )
    parser.add_argument(
        "--runtime-repeats", type=int, default=5,
        help="Number of complete sequence repeats used for runtime statistics.",
    )
    parser.add_argument(
        "--runtime-condition", type=str, default="unspecified",
        help="Condition label written to runtime benchmark outputs.",
    )
    parser.add_argument(
        "--runtime-output", type=str, default=None,
        help="JSON output path for raw repeats and aggregate runtime statistics.",
    )
    parser.add_argument("opts", help="Modify config options using the command-line", default=None,
                        nargs=argparse.REMAINDER, )

    # det args
    parser.add_argument("-c", "--ckpt", default=None, type=str, help="ckpt for eval")
    parser.add_argument("--conf", default=0.1, type=float, help="test conf")
    parser.add_argument("--nms", default=0.7, type=float, help="test nms threshold")
    parser.add_argument("--tsize", default=None, type=int, help="test img size")
    parser.add_argument("--seed", default=None, type=int, help="eval seed")

    # tracking args
    parser.add_argument("--track_thresh", type=float, default=0.6, help="detection confidence threshold")
    parser.add_argument("--iou_thresh", type=float, default=0.3, help="the iou threshold in Sort for matching")
    parser.add_argument("--min_hits", type=int, default=3, help="min hits to create track in SORT")
    parser.add_argument("--inertia", type=float, default=0.2, help="the weight of VDC term in cost matrix")
    parser.add_argument("--deltat", type=int, default=3, help="time step difference to estimate direction")
    parser.add_argument("--motion-model", "--motion_model", choices=("cv", "ca"), default="cv",
                        help="track motion model: historical 9-state CV or 11-state CA")
    parser.add_argument("--motion-dt", "--motion_dt", type=float, default=1.0,
                        help="frame interval used by the motion transition matrix")
    parser.add_argument("--ca-accel-q", "--ca_accel_q", type=float, default=0.1,
                        help="diagonal process-noise scale for CA acceleration states")
    parser.add_argument("--track_buffer", type=int, default=30, help="the frames for keep lost tracks")
    parser.add_argument("--match_thresh", type=float, default=0.9, help="matching threshold for tracking")
    parser.add_argument('--min-box-area', type=float, default=100, help='filter out tiny boxes')
    parser.add_argument("--gt-type", type=str, default="_val_half", help="suffix to find the gt annotation")
    parser.add_argument("--mot20", dest="mot20", default=False, action="store_true", help="test mot20.")
    parser.add_argument("--public", action="store_true", help="use public detection")
    parser.add_argument('--asso', default="iou", help="similarity function: iou/giou/diou/ciou/ctdis")
    parser.add_argument("--use_byte", dest="use_byte", default=False, action="store_true", help="use byte in tracking.")

    parser.add_argument("--TCM_first_step", default=False, action="store_true", help="use TCM in first step.")
    parser.add_argument("--TCM_byte_step", default=False, action="store_true", help="use TCM in byte step.")
    parser.add_argument("--TCM_first_step_weight", type=float, default=1.0, help="TCM first step weight")
    parser.add_argument("--TCM_byte_step_weight", type=float, default=1.0, help="TCM second step weight")
    parser.add_argument("--with_reid", default=False, action="store_true", help="use ReID.")

    # for fast reid
    parser.add_argument("--EG_weight_high_score", default=0.0, type=float,
                        help="weight of appearance cost matrix when using EG")
    parser.add_argument("--EG_weight_low_score", default=0.0, type=float,
                        help="weight of appearance cost matrix when using EG")
    parser.add_argument("--low_thresh", default=0.1, type=float, help="threshold of low score detections for BYTE")
    parser.add_argument("--high_score_matching_thresh", default=0.8, type=float,
                        help="matching threshold for detections with high score")
    parser.add_argument("--low_score_matching_thresh", default=0.5, type=float,
                        help="matching threshold for detections with low score")
    parser.add_argument("--alpha", default=0.8, type=float, help="momentum of embedding update")
    parser.add_argument("--with_fastreid", dest="with_fastreid", default=False, action="store_true",
                        help="use FastReID flag.")
    parser.add_argument("--fast_reid_config", dest="fast_reid_config",
                        default=r"fast_reid/configs/CUHKSYSU_DanceTrack/sbs_S50.yml", type=str,
                        help="reid config file path")
    parser.add_argument("--fast_reid_weights", dest="fast_reid_weights",
                        default=r"fast_reid/logs/CUHKSYSU_DanceTrack/sbs_S50/model_final.pth", type=str,
                        help="reid weight path")
    parser.add_argument("--with_longterm_reid", dest="with_longterm_reid", default=False, action="store_true",
                        help="use long-term reid features for association.")
    parser.add_argument("--longterm_reid_weight", default=0.0, type=float,
                        help="weight of appearance cost matrix when using long term reid features in 1st stage association")
    parser.add_argument("--longterm_reid_weight_low", default=0.0, type=float,
                        help="weight of appearance cost matrix when using long term reid features in 2nd stage association")
    parser.add_argument("--with_longterm_reid_correction", dest="with_longterm_reid_correction", default=False,
                        action="store_true", help="use long-term reid features for association correction.")
    parser.add_argument("--longterm_reid_correction_thresh", default=1.0, type=float,
                        help="threshold of correction when using long term reid features in 1st stage association")
    parser.add_argument("--longterm_reid_correction_thresh_low", default=1.0, type=float,
                        help="threshold of correction when using long term reid features in 2nd stage association")
    parser.add_argument("--longterm_bank_length", type=int, default=30, help="max length of reid feat bank")
    parser.add_argument("--adapfs", dest="adapfs", default=False, action="store_true",
                        help="Adaptive Feature Smoothing.")
    parser.add_argument("--adaptive_reid_fusion", dest="adaptive_reid_fusion", default=False, action="store_true",
                        help="Scale Re-ID association cost by detection confidence.")
    parser.add_argument("--reid_scale_min", default=0.75, type=float,
                        help="Re-ID multiplier used when detection confidence approaches one.")
    parser.add_argument("--reid_scale_max", default=1.25, type=float,
                        help="Re-ID multiplier used when detection confidence approaches zero.")
    parser.add_argument("--nonlinear_confidence_mapping", dest="nonlinear_confidence_mapping",
                        default=False, action="store_true",
                        help="Use a power mapping from detection confidence to Re-ID weight.")
    parser.add_argument("--confidence_mapping_gamma", default=2.0, type=float,
                        help="Exponent of the nonlinear confidence-to-ReID mapping.")
    parser.add_argument("--reid_only_association", dest="reid_only_association", default=False,
                        action="store_true", help="Use only Re-ID distance for track-detection association.")
    parser.add_argument("--fish_iou_candidate_gate", dest="fish_iou_candidate_gate", default=False,
                        action="store_true", help="Restrict Re-ID association candidates by FishIoU.")
    parser.add_argument("--fish_iou_gate_threshold", default=0.15, type=float,
                        help="Minimum FishIoU similarity allowed for first-stage candidates.")
    parser.add_argument("--uncertainty_dynamic_fusion", dest="uncertainty_dynamic_fusion", default=False,
                        action="store_true", help="Adapt Re-ID cost to UKF prediction uncertainty.")
    parser.add_argument("--uncertainty_reid_gain", default=0.50, type=float,
                        help="Maximum relative Re-ID gain at high UKF uncertainty.")
    parser.add_argument("--low_conf_reid_recovery", dest="low_conf_reid_recovery", default=False, action="store_true",
                        help="Use Re-ID assisted recovery for low-confidence detections in BYTE second stage.")
    parser.add_argument("--low_conf_reid_weight", default=0.20, type=float,
                        help="Appearance cost weight in low-confidence recovery.")
    parser.add_argument("--low_conf_iou_gate", default=0.10, type=float,
                        help="Minimum IoU candidate gate for low-confidence recovery.")
    parser.add_argument("--tracklet_confidence_boost", dest="tracklet_confidence_boost", default=False,
                        action="store_true",
                        help="Use tracklet-guided soft confidence calibration before association.")
    parser.add_argument("--conf_boost_beta", default=0.45, type=float,
                        help="Strength of tracklet-guided confidence calibration.")
    parser.add_argument("--conf_boost_max_gain", default=0.25, type=float,
                        help="Maximum confidence increase allowed for one detection.")
    parser.add_argument("--conf_boost_min_support", default=0.55, type=float,
                        help="Minimum tracklet support required to calibrate a detection.")
    parser.add_argument("--conf_boost_fish_weight", default=0.70, type=float,
                        help="FishIoU weight in tracklet support; the remainder weights Re-ID.")
    parser.add_argument("--conf_boost_appearance_margin", default=0.10, type=float,
                        help="Top-1/top-2 Re-ID margin used to estimate appearance reliability.")
    parser.add_argument("--conf_boost_min_track_hits", default=3, type=int,
                        help="Track hits required for full tracklet reliability.")
    parser.add_argument("--conf_boost_age_tau", default=3.0, type=float,
                        help="Time constant for stale-track reliability decay.")
    parser.add_argument("--appearance_reliability_gating", dest="appearance_reliability_gating",
                        default=False, action="store_true",
                        help="Gate Re-ID association cost using the top-1/top-2 appearance margin.")
    parser.add_argument("--appearance_margin_tau", default=0.10, type=float,
                        help="Re-ID similarity margin required for full appearance reliability.")
    parser.add_argument("--appearance_min_scale", default=0.25, type=float,
                        help="Minimum retained fraction of the Re-ID association weight.")
    parser.add_argument("--mahalanobis_gating", dest="mahalanobis_gating", default=False, action="store_true",
                        help="Reject implausible track-detection pairs using UKF Mahalanobis gating.")
    parser.add_argument("--mahalanobis_threshold", default=11.070, type=float,
                        help="Chi-square gating threshold for 5-D box state (default: 95%% quantile).")
    # ECC for CMC
    parser.add_argument("--ECC", dest="ECC", default=False, action="store_true", help="use ECC for CMC.")

    # for kitti/bdd100k inference with public detections
    parser.add_argument('--raw_results_path', type=str, default="exps/permatrack_kitti_test/",
                        help="path to the raw tracking results from other tracks")
    parser.add_argument('--out_path', type=str, help="path to save output results")
    parser.add_argument("--dataset", type=str, default="mot17", help="kitti or bdd")
    parser.add_argument("--hp", action="store_true", help="use head padding to add the missing objects during \
            initializing the tracks (offline).")

    # for demo video
    parser.add_argument("--demo_type", default="image", help="demo type, eg. image, video and webcam")
    parser.add_argument("--path", default="./videos/demo.mp4", help="path to images or video")
    parser.add_argument("--demo_dancetrack", default=False, action="store_true",
                        help="only for dancetrack demo, replace timestamp with dancetrack sequence name.")
    parser.add_argument("--camid", type=int, default=0, help="webcam demo camera id")
    parser.add_argument(
        "--save_result",
        action="store_true",
        help="whether to save the inference result of image/video",
    )
    parser.add_argument(
        "--aspect_ratio_thresh", type=float, default=1.6,
        help="threshold for filtering out boxes of which aspect ratio are above the given value."
    )
    parser.add_argument('--min_box_area', type=float, default=10, help='filter out tiny boxes')
    parser.add_argument(
        "--device",
        default="gpu",
        type=str,
        help="device to run our model, can either be cpu or gpu",
    )
    parser.add_argument(
        "--tracklet_reid_ema",
        dest="tracklet_reid_ema",
        default=False,
        action="store_true",
        help="use EMA tracklet Re-ID feature memory"
    )

    parser.add_argument(
        "--reid_ema_momentum",
        default=0.9,
        type=float,
        help="momentum of tracklet Re-ID EMA feature"
    )

    return parser


def args_merge_params_form_exp(args, exp):
    for k, v in exp.__dict__.items():
        setattr(args, k, v)
