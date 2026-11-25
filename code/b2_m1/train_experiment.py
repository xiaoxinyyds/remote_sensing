"""Entry point for one formal B2 or M1 experiment fold."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from oatf.training.formal_runner import main


if __name__ == "__main__":
    main()
