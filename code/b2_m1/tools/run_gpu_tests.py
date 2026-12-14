"""Run prototype invariants on the local CUDA GPU, with a saved report."""
import os
os.environ['OATF_TEST_DEVICE'] = 'cuda'
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import sys
import unittest
import torch

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / 'src'))


def main():
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; GPU validation cannot fall back to CPU')
    torch.set_num_threads(2)
    torch.cuda.reset_peak_memory_stats()
    stream = io.StringIO()
    suite = unittest.defaultTestLoader.discover(str(PROJECT / 'tests'), pattern='test_*.py')
    result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
    log = stream.getvalue()
    print(log)
    report = {'status': 'passed' if result.wasSuccessful() else 'failed',
              'checked_at_utc': datetime.now(timezone.utc).isoformat(),
              'device': 'cuda', 'gpu': torch.cuda.get_device_name(0), 'torch': torch.__version__,
              'test_count': result.testsRun, 'failures': len(result.failures),
              'errors': len(result.errors), 'skipped': len(result.skipped),
              'peak_allocated_mib': torch.cuda.max_memory_allocated()/2**20,
              'peak_reserved_mib': torch.cuda.max_memory_reserved()/2**20}
    target = PROJECT / 'outputs/prototype_validation'
    target.mkdir(parents=True, exist_ok=True)
    (target / 'gpu_unittest.log').write_text(log, encoding='utf-8')
    (target / 'gpu_unittest.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(report, indent=2))
    return 0 if result.wasSuccessful() else 1


if __name__ == '__main__':
    raise SystemExit(main())
