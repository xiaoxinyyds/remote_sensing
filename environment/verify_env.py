"""Verify an experiment environment with tiny CPU or CUDA tensors."""

import argparse
from importlib.metadata import PackageNotFoundError, version
import json
import platform


PROFILES = {
    "b0-cu128": {
        "python": "3.11",
        "numpy": "1.26.4",
        "torch": "2.7.0+cu128",
        "cuda": "12.8",
        "extra": {
            "torch-scatter": "2.1.2+pt27cu128",
            "pandas": "2.2.3",
            "geopandas": "1.1.4",
            "visdom": "0.2.4",
            "torchnet": "0.0.4",
            "setuptools": "80.9.0",
            "wheel": "0.45.1",
        },
    },
    "pastis-r-cu130": {
        "python": "3.12.3",
        "numpy": "2.4.6",
        "torch": "2.12.1+cu130",
        "cuda": "13.0",
        "extra": {},
    },
    "pastis-r-cpu": {
        "python": "3.12",
        "numpy": "2.4.6",
        "torch": "2.12.1+cpu",
        "cuda": None,
        "extra": {},
    },
}


def installed(package):
    try:
        return version(package)
    except PackageNotFoundError:
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=["inspect", *PROFILES], default="inspect")
    args = parser.parse_args()
    expected = PROFILES.get(args.profile)
    report = {
        "profile": args.profile,
        "python": platform.python_version(),
        "system": platform.system(),
        "machine": platform.machine(),
        "numpy": installed("numpy"),
        "torch": installed("torch"),
    }
    errors = []
    if expected is not None:
        expected_python = expected["python"]
        actual_python = ".".join(report["python"].split(".")[:len(expected_python.split("."))])
        if actual_python != expected_python:
            errors.append(f"Python {expected_python} required, found {report['python']}")
        for key, wanted in {k: expected[k] for k in ("numpy", "torch")}.items():
            if report[key] != wanted:
                errors.append(f"{key} {wanted} required, found {report[key]}")
        report["extra"] = {k: installed(k) for k in expected["extra"]}
        for key, wanted in expected["extra"].items():
            if report["extra"][key] != wanted:
                errors.append(f"{key} {wanted} required, found {report['extra'][key]}")
    if not errors:
        try:
            import numpy as np
            import torch

            report["torch_cuda_build"] = torch.version.cuda
            report["cuda_available"] = torch.cuda.is_available()
            use_cuda = expected is not None and expected["cuda"] is not None
            if expected is not None and torch.version.cuda != expected["cuda"]:
                errors.append(f"Expected CUDA build {expected['cuda']}, found {torch.version.cuda}")
            if use_cuda and not report["cuda_available"]:
                errors.append("CUDA device unavailable. Check the NVIDIA driver and GPU assignment.")
            if not errors:
                device = "cuda:0" if use_cuda else "cpu"
                array = np.array([1.0, 2.0, 3.0], dtype=np.float32)
                tensor = torch.from_numpy(array).to(device)
                if torch.sum(tensor.square()).item() != 14.0:
                    raise RuntimeError("Unexpected tensor result")
                if use_cuda:
                    gpu = torch.cuda.get_device_properties(0)
                    report["gpu_name"] = gpu.name
                    report["visible_gpu_memory_bytes"] = gpu.total_memory
                if args.profile == "b0-cu128":
                    from torch_scatter import scatter_max

                    maxima, _ = scatter_max(tensor, torch.tensor([0, 0, 1], device=device))
                    if maxima.tolist() != [2.0, 3.0]:
                        raise RuntimeError("Unexpected torch-scatter result")
                report["tensor_test"] = {"device": device, "passed": True}
        except (ImportError, RuntimeError, OSError) as exc:
            errors.append(f"{type(exc).__name__}: {exc}")

    report["passed"] = not errors
    if errors:
        report["errors"] = errors
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
