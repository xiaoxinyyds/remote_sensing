"""Train one original-PASTIS U-TAE/S2 fold on Featurize with batch_size=4."""
import argparse
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys

PROJECT = Path(__file__).resolve().parents[1]
REPOSITORY = PROJECT / "code" / "utae-paps"
DEFAULT_DATASET = Path("/home/featurize/data/PASTIS")
DEFAULT_RESULTS = PROJECT / "results" / "utae_s2_original_b4"
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_cloud_data import check_dataset

CONFIG = {
    "model": "utae",
    "encoder_widths": [64, 64, 64, 128],
    "decoder_widths": [32, 32, 64, 128],
    "out_conv": [32, 20],
    "str_conv_k": 4,
    "str_conv_s": 2,
    "str_conv_p": 1,
    "agg_mode": "att_group",
    "encoder_norm": "group",
    "n_head": 16,
    "d_model": 256,
    "d_k": 4,
    "num_workers": 0,
    "rdm_seed": 1,
    "device": "cuda",
    "display_step": 50,
    "cache": False,
    "epochs": 100,
    "batch_size": 4,
    "lr": 0.001,
    "mono_date": None,
    "ref_date": "2018-09-01",
    "num_classes": 20,
    "ignore_index": -1,
    "pad_value": 0,
    "padding_mode": "reflect",
    "val_every": 1,
    "val_after": 0,
}


def command_for(fold, dataset, results):
    config = dict(CONFIG, fold=fold, dataset_folder=str(dataset), res_dir=str(results))
    command = [sys.executable, "-u", "-B", str(REPOSITORY / "train_semantic.py")]
    for key, value in config.items():
        if value is None:
            continue
        if isinstance(value, bool):
            if value:
                command.append("--" + key)
            continue
        command += ["--" + key, json.dumps(value) if isinstance(value, list) else str(value)]
    return command


def verify_fold(results, fold):
    folder = results / f"Fold_{fold}"
    required = ["conf.json", "trainlog.json", "model.pth.tar", "test_metrics.json", "conf_mat.pkl"]
    for name in required:
        path = folder / name
        if not path.is_file() or path.stat().st_size == 0:
            raise RuntimeError(f"Missing or empty result: {path}")
    log = json.loads((folder / "trainlog.json").read_text(encoding="utf-8"))
    if set(log) != {str(epoch) for epoch in range(1, 101)}:
        raise RuntimeError("Training log does not contain exactly epochs 1 through 100.")
    for row in log.values():
        for key in ("train_loss", "train_IoU", "val_loss", "val_IoU"):
            if not math.isfinite(float(row[key])):
                raise RuntimeError(f"Non-finite metric: {key}")
    config = json.loads((folder / "conf.json").read_text(encoding="utf-8"))
    if config["batch_size"] != 4 or config["fold"] != fold or config["epochs"] != 100:
        raise RuntimeError("Saved configuration does not match the requested fold/batch4/100-epoch protocol.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", required=True, type=int, choices=range(1, 6))
    parser.add_argument("--dataset_folder", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--res_dir", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--dry_run", action="store_true")
    args = parser.parse_args()
    report = check_dataset(args.dataset_folder, verbose=True)
    dataset = Path(report["dataset_folder"])
    results = args.res_dir.expanduser().resolve()
    fold_dir = results / f"Fold_{args.fold}"
    if fold_dir.exists() and any(fold_dir.iterdir()):
        raise RuntimeError(f"Refusing to overwrite an existing fold: {fold_dir}")
    command = command_for(args.fold, dataset, results)
    print("Protocol: original PASTIS, U-TAE, S2 only, batch_size=4, epochs=100, seed=1", flush=True)
    print("Command:", subprocess.list2cmdline(command), flush=True)
    if args.dry_run:
        print("DRY RUN passed; no GPU training or result files were created.")
        return
    results.mkdir(parents=True, exist_ok=True)
    with (results / f"console_fold{args.fold}.log").open("x", encoding="utf-8") as stream:
        process = subprocess.Popen(command, cwd=REPOSITORY, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
        try:
            for line in process.stdout:
                print(line, end="", flush=True)
                stream.write(line)
                stream.flush()
            returncode = process.wait()
        except BaseException:
            process.terminate()
            process.wait()
            raise
    if returncode:
        raise RuntimeError(f"Training failed with exit code {returncode}; inspect console_fold{args.fold}.log")
    shutil.copy2(results / "conf.json", fold_dir / "conf.json")
    verify_fold(results, args.fold)
    print(f"Fold {args.fold} complete and verified: {fold_dir}", flush=True)


if __name__ == "__main__":
    main()
