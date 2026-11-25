"""Run one M2/M3 experiment fold; server/run_queue.py schedules complete suites."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from oatf.nextstage.runner import main

if __name__ == "__main__":
    main()
