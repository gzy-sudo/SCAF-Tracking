#!/usr/bin/env python3
"""Rerun Appendix A.2-A.5 on Sequence_07 with a frozen seed-0 protocol."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path


SCRIPT = Path(__file__).resolve()


def locate_project() -> Path | None:
    candidates = [Path.cwd(), *SCRIPT.parents]
    for candidate in candidates:
        if (candidate / "tools" / "train.py").is_file():
            return candidate.resolve()
    return None


PACKAGE_CANDIDATES = [
    parent for parent in SCRIPT.parents
    if parent.name == "appendix_a_seq07_v1_code"
]
PACKAGE = PACKAGE_CANDIDATES[0] if PACKAGE_CANDIDATES else None
SEED = 0
# The experiment file fixes these tuple-valued ranges. Do not pass them through
# BaseExp.merge: tuple("(1.10,1.30)") silently becomes characters.
ZOOM_IN_P = 0.50
SCA_P = 0.60
BLUR_P = 0.15
COLOR_P = 0.0
CONFIDENCES = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def configs() -> dict[str, dict[str, object]]:
    out: dict[str, dict[str, object]] = {}

    def add(family: str, value: float, p: float, blur: float, color: float) -> None:
        key = f"p{p:.2f}_b{blur:.2f}_c{color:.2f}"
        item = out.setdefault(key, {
            "key": key, "scale_probability": p, "blur_probability": blur,
            "color_probability": color, "families": [],
        })
        item["families"].append({"table": family, "setting": value})

    for value in (0.30, 0.45, 0.55, 0.60, 0.65, 0.70, 0.75):
        add("A.2", value, value, BLUR_P, COLOR_P)
    for value in (0.00, 0.05, 0.15, 0.25):
        add("A.3", value, SCA_P, value, COLOR_P)
    for value in (0.00, 0.10, 0.20, 0.30):
        add("A.4", value, SCA_P, BLUR_P, value)
    return out


def exp_name(key: str) -> str:
    return "appA_seq07_s0_" + key.replace(".", "")


def prediction_for(project: Path, experiment: str) -> Path | None:
    matches = list((project / "YOLOX_outputs" / experiment).rglob("Sequence_07.txt"))
    if len(matches) > 1:
        raise RuntimeError(f"Expected at most one prediction for {experiment}, found {matches}")
    return matches[0] if matches else None


def verify_prediction(path: Path) -> None:
    frames = set()
    with path.open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            fields = line.split(",")
            if len(fields) < 6:
                raise RuntimeError(f"Malformed MOT row {path}:{line_no}")
            frames.add(int(float(fields[0])))
    if not frames or max(frames) != 230:
        raise RuntimeError(f"Incomplete Seq07 prediction {path}: max frame={max(frames, default=0)}")


def run_logged(command: list[str], project: Path, log: Path, dry_run: bool) -> None:
    log.parent.mkdir(parents=True, exist_ok=True)
    print("RUN:", " ".join(command))
    if dry_run:
        return
    with log.open("w", encoding="utf-8") as output:
        result = subprocess.run(command, cwd=project, stdout=output,
                                stderr=subprocess.STDOUT, check=False)
    if result.returncode:
        raise RuntimeError(f"Command failed ({result.returncode}); inspect {log}")


def train_one(project: Path, package: Path, config: dict[str, object], init_ckpt: Path,
              dry_run: bool) -> Path:
    key = str(config["key"])
    name = exp_name(key)
    output = project / "YOLOX_outputs" / name
    ckpt = output / "best_ckpt.pth.tar"
    marker = output / "APPENDIX_A_TRAIN_COMPLETE.json"
    if marker.is_file():
        recorded = json.loads(marker.read_text(encoding="utf-8"))
        if not ckpt.is_file() or recorded.get("checkpoint_sha256") != sha256(ckpt):
            raise RuntimeError(f"Completed training checkpoint changed or is missing: {output}")
        return ckpt
    if output.exists() and not dry_run:
        if ckpt.is_file():
            print(f"Reuse existing checkpoint without marker: {ckpt}")
            return ckpt
        raise RuntimeError(
            f"Unmarked output exists without checkpoint: {output}. "
            "Preserve/inspect it before rerunning."
        )

    command = [
        sys.executable, "tools/train.py", "-f",
        "deploy/appendix_a_seq07_v1_code/exps/appendix_a_seed0.py",
        "-b", "2", "-d", "1", "--fp16", "-o", "-c", str(init_ckpt),
        "-expn", name,
        "scale_aware_probability", str(config["scale_probability"]),
        "scale_aware_zoom_in_probability", str(ZOOM_IN_P),
        "underwater_blur_probability", str(config["blur_probability"]),
        "underwater_color_probability", str(config["color_probability"]),
    ]
    run_logged(command, project, package / "logs" / f"train_{key}.log", dry_run)
    if dry_run:
        return ckpt
    if not ckpt.is_file():
        log = package / "logs" / f"train_{key}.log"
        tail = "\n".join(log.read_text(encoding="utf-8", errors="replace").splitlines()[-25:])
        raise RuntimeError(
            f"Training produced no checkpoint: {ckpt}. The training wrapper may have "
            f"swallowed an exception; inspect {log}. Last log lines:\n{tail}"
        )
    marker.write_text(json.dumps({
        "status": "complete", "seed": SEED, "config": config,
        "checkpoint": str(ckpt.resolve()), "checkpoint_sha256": sha256(ckpt),
    }, indent=2) + "\n", encoding="utf-8")
    return ckpt


def track_one(project: Path, package: Path, label: str, ckpt: Path, conf: float,
              reid_ckpt: Path, dry_run: bool) -> Path:
    experiment = f"{label}_track_conf{int(round(conf * 100)):03d}"
    output = project / "YOLOX_outputs" / experiment
    marker = output / "APPENDIX_A_TRACK_COMPLETE.json"
    if marker.is_file():
        recorded = json.loads(marker.read_text(encoding="utf-8"))
        pred = Path(recorded["prediction"])
        if pred.is_file() and recorded.get("prediction_sha256") == sha256(pred):
            verify_prediction(pred)
            return pred
        raise RuntimeError(f"Tracking output changed or is missing: {output}")

    command = [
        sys.executable, "tools/su_tracker.py", "-f", "exps/su_t_reid_fixed.py",
        "-b", "1", "-d", "1", "--fp16", "--fuse", "--expn", experiment,
        "-c", str(ckpt), "--conf", f"{conf:.2f}", "--nms", "0.70",
        "--track_thresh", "0.60", "--iou_thresh", "0.25", "--inertia", "0.05",
        "--deltat", "3", "--asso", "fishiou", "--use_byte",
        "--TCM_first_step", "--TCM_byte_step", "--with_reid", "--with_fastreid",
        "--EG_weight_high_score", "1.30", "--EG_weight_low_score", "1.20",
        "--with_longterm_reid_correction",
        "--longterm_reid_correction_thresh", "0.40",
        "--longterm_reid_correction_thresh_low", "0.40",
        "--fast_reid_config", "fast_reid/configs/SBS_S101.yml",
        "seed", str(SEED), "fast_reid_weights", str(reid_ckpt),
        "val_ann", "val.json", "eval_data_name", "valid",
    ]
    run_logged(command, project, package / "logs" / f"track_{experiment}.log", dry_run)
    if dry_run:
        return output / "_dry_run_prediction.txt"
    pred = prediction_for(project, experiment)
    if pred is None:
        raise RuntimeError(f"Tracking produced no Sequence_07.txt under {output}")
    verify_prediction(pred)
    marker.write_text(json.dumps({
        "status": "complete", "seed": SEED, "confidence_threshold": conf,
        "checkpoint": str(ckpt.resolve()), "checkpoint_sha256": sha256(ckpt),
        "prediction": str(pred.resolve()), "prediction_sha256": sha256(pred),
        "tracker": "Fixed SU-T; exps/su_t_reid_fixed.py",
    }, indent=2) + "\n", encoding="utf-8")
    return pred


def write_plan(package: Path, configs_by_key: dict[str, dict[str, object]]) -> None:
    results = package / "results"
    results.mkdir(parents=True, exist_ok=True)
    (results / "run_plan.json").write_text(json.dumps({
        "status": "planned", "sequence": "Sequence_07", "seed": SEED,
        "training_configs": list(configs_by_key.values()),
        "a5_confidence_thresholds": list(CONFIDENCES),
        "fixed_sca": {"zoom_in_probability": ZOOM_IN_P,
                      "zoom_in": [1.10, 1.30], "zoom_out": [0.75, 0.90],
                      "scale_probability": SCA_P,
                      "blur_probability": BLUR_P, "color_probability": COLOR_P},
        "tracker": {"config": "exps/su_t_reid_fixed.py", "conf_is_detector_threshold": True,
                    "nms": 0.70, "track_thresh": 0.60, "iou_thresh": 0.25,
                    "inertia": 0.05, "deltat": 3, "asso": "fishiou",
                    "byte": True, "tcm_first_step": True, "tcm_byte_step": True,
                    "appearance_weights": [1.30, 1.20],
                    "longterm_reid_correction_thresholds": [0.40, 0.40]},
    }, indent=2) + "\n", encoding="utf-8")


def evaluate_trackeval(project: Path, package: Path, trackeval_root: Path,
                       run_records: list[dict[str, object]]) -> list[dict[str, object]]:
    import numpy as np

    for name, value in (("float", float), ("int", int), ("bool", bool)):
        if not hasattr(np, name):
            setattr(np, name, value)
    sys.path.insert(0, str(trackeval_root))
    import trackeval

    output = package / "results"
    work = Path(tempfile.mkdtemp(prefix="appendix_a_trackeval_", dir=output))
    trackers = work / "trackers"
    for record in run_records:
        folder = trackers / str(record["run_id"]) / "data"
        folder.mkdir(parents=True, exist_ok=True)
        pred = Path(str(record["prediction"])).resolve()
        os.symlink(pred, folder / "Sequence_07.txt")
    seqmap = work / "seqmap.txt"
    seqmap.write_text("name\nSequence_07\n", encoding="utf-8")
    gt_root = project / "datasets" / "mft25" / "valid"
    eval_config = trackeval.Evaluator.get_default_eval_config()
    eval_config.update({"USE_PARALLEL": False, "PRINT_ONLY_COMBINED": False,
                        "OUTPUT_SUMMARY": False, "OUTPUT_DETAILED": False,
                        "PLOT_CURVES": False, "TIME_PROGRESS": True})
    ds_config = trackeval.datasets.MotChallenge2DBox.get_default_dataset_config()
    ds_config.update({
        "GT_FOLDER": str(gt_root), "TRACKERS_FOLDER": str(trackers),
        "OUTPUT_FOLDER": str(work / "metrics"),
        "TRACKERS_TO_EVAL": [str(r["run_id"]) for r in run_records],
        "CLASSES_TO_EVAL": ["pedestrian"], "BENCHMARK": "MFT25",
        "SPLIT_TO_EVAL": "valid", "INPUT_AS_ZIP": False,
        "DO_PREPROC": False, "TRACKER_SUB_FOLDER": "data",
        "OUTPUT_SUB_FOLDER": "", "SEQMAP_FILE": str(seqmap),
        "SEQ_INFO": None, "SKIP_SPLIT_FOL": True,
        "GT_LOC_FORMAT": "{gt_folder}/{seq}/gt/gt.txt",
    })
    evaluator = trackeval.Evaluator(eval_config)
    dataset = trackeval.datasets.MotChallenge2DBox(ds_config)
    evaluation, _ = evaluator.evaluate([dataset], [
        trackeval.metrics.HOTA({"THRESHOLD": 0.5, "PRINT_CONFIG": False}),
        trackeval.metrics.CLEAR({"THRESHOLD": 0.5, "PRINT_CONFIG": False}),
        trackeval.metrics.Identity({"THRESHOLD": 0.5, "PRINT_CONFIG": False}),
    ])
    values = evaluation[dataset.get_name()]
    rows = []
    for record in run_records:
        result = values[str(record["run_id"])]["Sequence_07"]["pedestrian"]
        hota = result["HOTA"]; clear = result["CLEAR"]; identity = result["Identity"]
        rows.append({
            **record,
            "HOTA": round(100 * float(np.nanmean(hota["HOTA"])), 3),
            "DetA": round(100 * float(np.nanmean(hota["DetA"])), 3),
            "AssA": round(100 * float(np.nanmean(hota["AssA"])), 3),
            "MOTA": round(100 * float(clear["MOTA"]), 3),
            "IDF1": round(100 * float(identity["IDF1"]), 3),
            "IDSW": int(clear["IDSW"]), "Frag": int(clear["Frag"]),
        })
    return rows


def save_csv(path: Path, rows: list[dict[str, object]]) -> None:
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader(); writer.writerows(rows)


def mean_sd(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    metrics = ("HOTA", "DetA", "AssA", "MOTA", "IDF1", "IDSW", "Frag")
    groups: dict[tuple[str, str], list[dict[str, object]]] = {}
    for row in rows:
        groups.setdefault((str(row["table"]), str(row["setting"])), []).append(row)
    summary = []
    for (table, setting), group in groups.items():
        item: dict[str, object] = {"table": table, "setting": setting, "n": len(group)}
        for metric in metrics:
            vals = [float(r[metric]) for r in group]
            item[f"{metric}_mean"] = vals[0]
            item[f"{metric}_sd"] = "" if len(vals) == 1 else 0.0
        summary.append(item)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, default=locate_project())
    parser.add_argument("--trackeval", type=Path, required=False)
    parser.add_argument("--init-checkpoint", type=Path, default=None)
    parser.add_argument("--baseline-checkpoint", type=Path, default=None)
    parser.add_argument("--reid-checkpoint", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.project is None:
        raise FileNotFoundError(
            "Cannot locate SU-T_B repository root (expected tools/train.py); "
            "run from SU-T_B or pass --project"
        )
    project = args.project.resolve()
    package = (PACKAGE or (project / "deploy" / "appendix_a_seq07_v1_code")).resolve()
    if not (project / "tools" / "train.py").is_file():
        raise FileNotFoundError(f"Run from SU-T_B or pass --project; not found: {project / 'tools/train.py'}")
    configs_by_key = configs()
    write_plan(package, configs_by_key)
    init_ckpt = (args.init_checkpoint or project / "pretrained" / "Checkpoint.pth.tar").resolve()
    baseline_ckpt = (args.baseline_checkpoint or project / "YOLOX_outputs" / "baseline_seed0" / "best_ckpt.pth.tar").resolve()
    reid_ckpt = (args.reid_checkpoint or project / "pretrained" / "ReID-Checkpoint.pth").resolve()
    if not args.dry_run:
        for p in (init_ckpt, baseline_ckpt, reid_ckpt,
                  project / "datasets/mft25/annotations/val.json",
                  project / "datasets/mft25/valid/Sequence_07/seqinfo.ini"):
            if not p.is_file():
                raise FileNotFoundError(f"Required frozen input missing: {p}")
        if args.trackeval is None or not (args.trackeval.resolve() / "trackeval" / "__init__.py").is_file():
            raise FileNotFoundError("Pass --trackeval pointing to a TrackEval checkout containing trackeval/__init__.py")

    # Keep one prediction per training configuration; A.2-A.4 share their
    # selected row, so the selected p=.60/b=.15/c=0 model is trained once.
    config_predictions: dict[str, Path] = {}
    run_records: list[dict[str, object]] = []
    for key, config in configs_by_key.items():
        ckpt = train_one(project, package, config, init_ckpt, args.dry_run)
        pred = track_one(project, package, f"{exp_name(key)}_a24", ckpt, 0.25, reid_ckpt, args.dry_run)
        config_predictions[key] = pred
        for family in config["families"]:
            run_records.append({"run_id": f"{family['table'].replace('.', '')}_{key}",
                                "table": family["table"], "setting": family["setting"],
                                "seed": SEED, "scale_probability": config["scale_probability"],
                                "blur_probability": config["blur_probability"],
                                "color_probability": config["color_probability"],
                                "confidence_threshold": 0.25, "prediction": str(pred)})

    selected_key = "p0.60_b0.15_c0.00"
    selected_ckpt = project / "YOLOX_outputs" / exp_name(selected_key) / "best_ckpt.pth.tar"
    base_pred = track_one(project, package, "appA_seq07_s0_baseline", baseline_ckpt,
                          0.25, reid_ckpt, args.dry_run)
    run_records.append({"run_id": "A5_baseline_conf025", "table": "A.5",
                        "setting": "Baseline", "seed": SEED,
                        "scale_probability": "", "blur_probability": "",
                        "color_probability": "", "confidence_threshold": 0.25,
                        "prediction": str(base_pred)})
    for conf in CONFIDENCES:
        pred = track_one(project, package, "appA_seq07_s0_selected_sca",
                         selected_ckpt, conf, reid_ckpt, args.dry_run)
        run_records.append({"run_id": f"A5_sca_conf{int(round(conf*100)):03d}",
                            "table": "A.5", "setting": f"SCA, conf={conf:.2f}",
                            "seed": SEED, "scale_probability": SCA_P,
                            "blur_probability": BLUR_P, "color_probability": COLOR_P,
                            "confidence_threshold": conf, "prediction": str(pred)})
    if args.dry_run:
        print(f"Dry run complete: {len(configs_by_key)} unique training configs; "
              f"{len(run_records)} TrackEval rows after deduplication.")
        return

    rows = evaluate_trackeval(project, package, args.trackeval.resolve(), run_records)
    save_csv(package / "results" / "metrics.csv", rows)
    # This is a single seed-0 rerun. Keep the legacy filename for convenience,
    # but leave SD blank: one run cannot estimate between-seed variability.
    save_csv(package / "results" / "mean_sd.csv", mean_sd(rows))
    inputs = {str(p): sha256(p) for p in (init_ckpt, baseline_ckpt, reid_ckpt,
        project / "datasets/mft25/annotations/val.json",
        project / "datasets/mft25/valid/Sequence_07/gt/gt.txt")}
    complete = {"status": "complete", "sequence": "Sequence_07",
                "role": "validation-only Appendix A sensitivity rerun",
                "seed": SEED, "unique_training_configs": len(configs_by_key),
                "metric_rows": len(rows), "inputs_sha256": inputs,
                "trackeval_root": str(args.trackeval.resolve()),
                "output": "metrics.csv", "note": "Single seed; SD is not estimated."}
    (package / "results" / "COMPLETE.json").write_text(
        json.dumps(complete, indent=2) + "\n", encoding="utf-8")
    print("Complete:", package / "results")


if __name__ == "__main__":
    main()
