"""Start MCAR-Net training on the selected CUDA GPUs."""

import os
import runpy
import sys
from pathlib import Path


def main():
    args = sys.argv[1:]
    if not any(arg == "--config" or arg.startswith("--config=") for arg in args):
        config = Path(__file__).resolve().parent / "configs" / "NH-HAZE" / "mcar_t.json"
        sys.argv[1:1] = ["--config", str(config)]

    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    if "-h" not in args and "--help" not in args:
        import torch

        device_count = torch.cuda.device_count()
        if device_count == 0:
            raise SystemExit(
                "No CUDA GPU is visible. Check CUDA_VISIBLE_DEVICES and verify CUDA is available."
            )
        devices = ", ".join(torch.cuda.get_device_name(index) for index in range(device_count))
        print(f"Training with {device_count} visible CUDA GPU(s): {devices}", flush=True)

    runpy.run_module("main", run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
