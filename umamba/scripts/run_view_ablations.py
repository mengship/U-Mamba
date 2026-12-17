"""Run the BraTS2020 view ablations from the U-Mamba checkout. Default: preview only."""

import argparse
import csv
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import shlex
import statistics
import subprocess
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
DATASET = "Dataset705_BraTS2020"
TRAINER = "nnUNetTrainerUMambaEncRTHD_StageAwareDecoder_SkipCalibration_{}_150epochs"
VARIANTS = {"single": "SingleView", "independent": "IndependentWeights"}
REGIONS = {"WT": "(1, 2, 3)", "TC": "(2, 3)", "ET": "(3,)"}
HD_SCRIPT = ROOT / "0607" / "compute_brats_hd95.py"
# Five ordered validation folds from the original study, sorted within each fold.
SPLIT_SHA256 = "08b29b319ca094ad197a8e80d0bda4233e0123e96790f6c1861608a8c680eacc"


def dataset_path(name):
    return Path(os.getenv(name) or ROOT.parent / "data" / name).expanduser().resolve() / DATASET


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def reference_splits(preprocessed):
    path = ROOT / "splits_final.json"
    if not path.is_file():
        path = preprocessed / "splits_final.json"
    splits = read_json(path)
    folds = [sorted(s["val"]) for s in splits]
    signature = hashlib.sha256(json.dumps(folds, separators=(",", ":")).encode()).hexdigest()
    cases = {case for fold in folds for case in fold}
    if (signature != SPLIT_SHA256 or len(cases) != 369
            or any(sorted(s["train"]) != sorted(cases - set(s["val"])) for s in splits)):
        raise ValueError(f"{path}: expected the original BraTS2020 five folds (369 cases).")
    return splits


def check_data(preprocessed, reference):
    """Do not let nnU-Net generate a new split or use a different dataset numbered 705."""
    splits = read_json(preprocessed / "splits_final.json")
    if len(splits) != 5 or any(
        sorted(a[key]) != sorted(b[key])
        for a, b in zip(splits, reference) for key in ("train", "val")
    ):
        raise ValueError("Train/validation IDs differ from umamba/splits_final.json.")
    # on_train_start copies this file even if preprocessing has already finished.
    read_json(preprocessed / "dataset_fingerprint.json")
    plans = read_json(preprocessed / "nnUNetPlans.json")
    config = plans["configurations"]["3d_fullres"]
    if (plans["dataset_name"] != DATASET or plans["plans_name"] != "nnUNetPlans"
            or config["patch_size"] != [128] * 3 or config["batch_size"] != 2):
        raise ValueError("Expected BraTS2020, nnUNetPlans, 128³ patches and batch size 2.")
    dataset = read_json(preprocessed / "dataset.json")
    # nnU-Net assigns output channels in the insertion order of labels.
    regions = [v for v in dataset["labels"].values() if v != 0]
    if (dataset["labels"].get("background") != 0 or dataset["file_ending"] != ".nii.gz"
            or dataset.get("regions_class_order") != [1, 2, 3]
            or regions not in ([[1, 2, 3], [2, 3], [3]], [[1, 2, 3], [2, 3], 3])):
        raise ValueError("Expected .nii.gz and foreground regions ordered WT, TC, ET (1/2/3).")
    channels = dataset["channel_names"]
    if set(channels) != {"0", "1", "2", "3"}:
        raise ValueError("BraTS requires four channels indexed 0 through 3.")
    names = ["".join(c for c in channels[str(i)].lower() if c.isalnum()) for i in range(4)]
    aliases = ({"t1", "t1w", "t1n"}, {"t1ce", "t1c", "t1gd", "t1gde", "t1post", "t1wce"},
               {"t2", "t2w"}, {"flair", "t2flair", "t2f"})
    if not all(n in group for n, group in zip(names, aliases)):
        raise ValueError(f"Verify modality order T1/T1ce/T2/FLAIR against the original run: {channels}")
    import numpy as np
    volume_dir = preprocessed / config["data_identifier"]
    for split in splits:
        for case in split["val"]:
            volume = volume_dir / (case + ".npz")
            for path in (preprocessed / "gt_segmentations" / (case + ".nii.gz"), volume,
                         volume_dir / (case + ".pkl")):
                if not path.is_file() or not path.stat().st_size:
                    raise FileNotFoundError(path)
            try:
                with zipfile.ZipFile(volume) as archive:
                    if not {"data.npy", "seg.npy"}.issubset(archive.namelist()):
                        raise ValueError(f"Incomplete nnU-Net archive: {volume}")
            except zipfile.BadZipFile as error:
                raise ValueError(f"Check damaged archive {volume}") from error
            # nnU-Net preferentially reads unpacked arrays, even after an interrupted unpack.
            for suffix, count in ((".npy", 4), ("_seg.npy", 1)):
                path = volume_dir / (case + suffix)
                if path.is_file():
                    try:
                        array = np.load(path, mmap_mode="r", allow_pickle=False)
                        if array.ndim != 4 or array.shape[0] != count:
                            raise ValueError(f"Unexpected shape {array.shape}")
                        del array
                    except (OSError, ValueError, EOFError) as error:
                        raise ValueError(f"Check unpacked cache {path}: {error}") from error


def check_models(variants, preprocessed):
    """Construct on CPU using server plans and the same trainer lookup as nnUNetv2_train."""
    sys.path.insert(0, str(ROOT))
    import torch
    from nnunetv2.nets.rthd_modules import TriViewVMambaBlock
    from nnunetv2.utilities.find_class_by_name import recursive_find_python_class
    from nnunetv2.utilities.plans_handling.plans_handler import PlansManager

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for training.")
    if not HD_SCRIPT.is_file():
        raise FileNotFoundError(HD_SCRIPT)
    for dependency in ("nibabel", "scipy.ndimage", "selective_scan_cuda"):
        importlib.import_module(dependency)
    dataset = read_json(preprocessed / "dataset.json")
    for variant in variants:
        name = TRAINER.format(VARIANTS[variant])
        trainer = recursive_find_python_class(
            str(ROOT / "nnunetv2/training/nnUNetTrainer"), name, "nnunetv2.training.nnUNetTrainer"
        )
        plans = PlansManager(read_json(preprocessed / "nnUNetPlans.json"))
        model = trainer.build_network_architecture(plans, dataset, plans.get_configuration("3d_fullres"), 4)
        blocks = [b for b in model.modules() if isinstance(b, TriViewVMambaBlock)]
        scans = [s for b in blocks for s in
                 (b.vmamba_2d, b.vmamba_axial, b.vmamba_coronal, b.vmamba_sagittal) if s is not None]
        expected = 7 if variant == "single" else 21
        if len(blocks) != 7 or len({id(s) for s in scans}) != expected:
            raise RuntimeError(f"{name}: unexpected ETSM or SS2D count.")
        scan_count = sum(p.numel() for scan in scans for p in scan.parameters())
        if scan_count != (3085056 if variant == "single" else 9255168):
            raise RuntimeError(f"{name}: SS2D parameters ({scan_count}) differ from Table 7.")
        model_count = sum(p.numel() for p in model.parameters())
        print(f"{name}: {len(scans)} SS2Ds, {scan_count:,} scan parameters, {model_count:,} total")
        del model, blocks, scans


def smoke_step(trainer):
    """Exercise the real loader, deep supervision, backward pass and a validation patch."""
    import torch
    trainer.initialize()
    if trainer.num_epochs != 150 or trainer.num_input_channels != 4 or trainer.batch_size != 2:
        raise RuntimeError("Unexpected training schedule, channels or batch size.")
    train_loader, val_loader = trainer.get_dataloaders()
    batch = next(train_loader)
    if tuple(batch["data"].shape) != (2, 4, 128, 128, 128):
        raise RuntimeError(f"Unexpected patch shape: {batch['data'].shape}")
    trainer.network.train()
    # GradScaler may legitimately skip the initial optimizer step after an overflow.
    for _ in range(6):
        scale = trainer.grad_scaler.get_scale() if trainer.grad_scaler is not None else None
        loss = float(trainer.train_step(batch)["loss"])
        if not math.isfinite(loss):
            raise RuntimeError("Non-finite training loss.")
        if scale is None or trainer.grad_scaler.get_scale() >= scale:
            break
    else:
        raise RuntimeError("AMP repeatedly skipped the optimizer step.")
    if not trainer.optimizer.state:
        raise RuntimeError("No SGD momentum state after the optimizer step.")
    trainer.network.eval()
    with torch.no_grad():
        val_loss = float(trainer.validation_step(next(val_loader))["loss"])
    if not math.isfinite(val_loss):
        raise RuntimeError("Non-finite validation loss.")


def gpu_smoke(variants, fold, preprocessed):
    """Run before importing nnU-Net so that its output paths resolve inside a temporary tree."""
    import torch
    with tempfile.TemporaryDirectory(prefix="table5a-smoke-") as scratch:
        os.environ["nnUNet_results"] = scratch
        os.environ["nnUNet_preprocessed"] = str(preprocessed.parent)
        os.environ["nnUNet_n_proc_DA"] = "0"
        check_models(variants, preprocessed)
        from nnunetv2.run.run_training import get_trainer_from_args
        from nnunetv2.paths import nnUNet_results
        if Path(nnUNet_results).resolve() != Path(scratch).resolve():
            raise RuntimeError("Smoke test requires a separate temporary output folder.")
        torch.set_num_threads(1)
        torch.backends.cudnn.benchmark = True
        for variant in variants:
            name = TRAINER.format(VARIANTS[variant])
            torch.cuda.reset_peak_memory_stats()
            trainer = get_trainer_from_args(DATASET, "3d_fullres", fold, name, use_compressed=True)
            smoke_step(trainer)
            torch.cuda.synchronize()
            peak = torch.cuda.max_memory_allocated() / 1024**3
            print(f"GPU smoke OK: {variant}, fold {fold}, peak allocated {peak:.2f} GiB", flush=True)
            del trainer
            torch.cuda.empty_cache()


def fold_scores(folder, expected, gt, collect_only):
    validation = folder / "validation"
    summary = read_json(validation / "summary.json")
    cases = [Path(row["prediction_file"]).name for row in summary["metric_per_case"]]
    if sorted(cases) != expected:
        raise ValueError(f"{validation}: wrong or incomplete validation cases.")
    hd_path = folder / "hd95.csv"
    if not hd_path.is_file() and not collect_only:
        if sorted(p.name for p in validation.glob("*.nii.gz")) != expected:
            raise ValueError(f"{validation}: missing or unexpected predictions.")
        # A killed evaluation must not leave a partial CSV that looks complete on restart.
        with tempfile.TemporaryDirectory(dir=folder) as work:
            staged = Path(work) / "hd95.csv"
            subprocess.run([sys.executable, str(HD_SCRIPT), "--pred-dir", str(validation),
                            "--gt-dir", str(gt), "--csv", str(staged)], check=True)
            with staged.open(encoding="utf-8-sig", newline="") as f:
                if sorted(row["case"] for row in csv.DictReader(f)) != expected:
                    raise ValueError(f"{validation}: incomplete HD95 output.")
            staged.replace(hd_path)
    with hd_path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if sorted(row["case"] for row in rows) != expected:
        raise ValueError(f"{hd_path}: wrong or incomplete HD95 cases.")
    dice = []
    by_case = {row["case"]: row for row in rows}
    for region, key in REGIONS.items():
        if key == "(3,)" and key not in summary["mean"]:
            key = "3"
        scores = [float(row["metrics"][key]["Dice"]) for row in summary["metric_per_case"]]
        valid = [d for d in scores if not math.isnan(d)]
        if not valid or not all(0 <= d <= 1 for d in valid):
            raise ValueError(f"{validation}: invalid Dice in {key}.")
        value = statistics.mean(valid)
        if not math.isclose(value, summary["mean"][key]["Dice"], abs_tol=1e-7):
            raise ValueError(f"{validation}: case-level Dice disagrees with mean for {key}.")
        for row in summary["metric_per_case"]:
            metric = row["metrics"][key]
            if "n_ref" in metric and "n_pred" in metric:
                case = Path(row["prediction_file"]).name
                empty = int(metric["n_ref"] == 0) + int(metric["n_pred"] == 0)
                distance = float(by_case[case][region])
                if not (math.isfinite(distance), distance == math.inf, math.isnan(distance))[empty]:
                    raise ValueError(f"{hd_path}: empty-mask mismatch for {case}, {region}.")
        dice.append(100 * value)
    hd = []
    for region in REGIONS:
        values = [float(row[region]) for row in rows]
        finite = [v for v in values if math.isfinite(v)]
        if not finite or min(finite) < 0:
            raise ValueError(f"{hd_path}: invalid or unavailable {region} HD95.")
        hd.append(statistics.mean(finite))
    return {"Dice (%)": dice, "HD95 (mm)": hd}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Verify dataset, GPU and networks without training.")
    mode.add_argument("--smoke", action="store_true", help="Try one training and validation batch on the first selected fold.")
    mode.add_argument("--run", action="store_true", help="Train and evaluate missing folds sequentially.")
    mode.add_argument("--collect", action="store_true", help="Only read existing summary.json and hd95.csv.")
    parser.add_argument("--folds", nargs="+", type=int, choices=range(5), default=list(range(5)))
    parser.add_argument("--models", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    args = parser.parse_args()
    if len(set(args.folds)) != len(args.folds) or len(set(args.models)) != len(args.models):
        parser.error("Specify each fold and model only once.")

    preprocessed = dataset_path("nnUNet_preprocessed")
    results = dataset_path("nnUNet_results")
    reference = reference_splits(preprocessed)
    if args.check or args.run or args.smoke:
        print(f"Preprocessed: {preprocessed}\nResults: {results}", flush=True)
        check_data(preprocessed, reference)
        if args.smoke:
            gpu_smoke(args.models, args.folds[0], preprocessed)
            print("All smoke tests passed. No production checkpoints or metrics written.")
            return
        check_models(args.models, preprocessed)
        if args.check:
            print("Checks passed. No training started.")
            return

    for variant in args.models:
        name = TRAINER.format(VARIANTS[variant])
        scores = []
        for fold in args.folds:
            folder = results / f"{name}__nnUNetPlans__3d_fullres" / f"fold_{fold}"
            cmd = [sys.executable, "-m", "nnunetv2.run.run_training", DATASET,
                   "3d_fullres", str(fold), "-tr", name]
            if not args.collect and not (folder / "validation/summary.json").is_file():
                if (folder / "hd95.csv").exists():
                    raise RuntimeError(f"Inspect old hd95.csv without matching validation summary in {folder}.")
                if (folder / "checkpoint_final.pth").is_file():
                    cmd.append("--val")
                elif any((folder / file).is_file() for file in ("checkpoint_latest.pth", "checkpoint_best.pth")):
                    cmd.append("--c")
                elif folder.exists() and any(folder.iterdir()):
                    raise RuntimeError(f"Inspect existing files before restarting {folder}.")
                print(shlex.join(cmd), flush=True)
                if args.run:
                    env = dict(os.environ, nnUNet_preprocessed=str(preprocessed.parent),
                               nnUNet_results=str(results.parent))
                    subprocess.run(cmd, cwd=ROOT, env=env, check=True)
            elif not args.collect:
                print(f"Existing validation, skipping training: {folder}")
            if args.run or args.collect:
                expected = sorted(case + ".nii.gz" for case in reference[fold]["val"])
                row = fold_scores(folder, expected, preprocessed / "gt_segmentations", args.collect)
                scores.append(row)
                for metric, values in row.items():
                    print(f"{variant} f{fold} {metric} WT/TC/ET {values} mean {statistics.mean(values):.6f}")
        if len(scores) == 5:
            for metric in scores[0]:
                regions = [row[metric] for row in scores]
                averages = [statistics.mean(r) for r in regions]
                print(f"{variant} five folds {metric} WT/TC/ET {[statistics.mean(c) for c in zip(*regions)]} "
                      f"mean ± SD {statistics.mean(averages):.6f} ± {statistics.stdev(averages):.6f}")


if __name__ == "__main__":
    main()
