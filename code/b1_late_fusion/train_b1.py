"""Entry point for the three-modality B1 Late Fusion experiment."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from oatf.training.runner import main


if __name__ == "__main__":
    main()
