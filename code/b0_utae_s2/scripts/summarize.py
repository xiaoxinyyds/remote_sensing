"""Aggregate five completed U-TAE folds using their summed confusion matrices."""
import argparse
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]
REPOSITORY = PROJECT / "code" / "utae-paps"
sys.path.insert(0, str(REPOSITORY))
from train_semantic import overall_performance
from run_fold import verify_fold


class Config:
    num_classes = 20
    ignore_index = -1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--res_dir", type=Path,
                        default=PROJECT / "results" / "utae_s2_original_b4")
    args = parser.parse_args()
    Config.res_dir = str(args.res_dir.expanduser().resolve())
    for fold in range(1, 6):
        verify_fold(args.res_dir, fold)
    overall_performance(Config)


if __name__ == "__main__":
    main()
