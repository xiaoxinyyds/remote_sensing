"""Development-only fixed-training-batch entry point for the isolated prototype."""
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT / "src"))

from oatf.training.prototype_runner import main


if __name__ == "__main__":
    main()
