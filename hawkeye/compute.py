"""
Laptop/Pi compute setup.

Use the NVIDIA GPU when the CUDA build of PyTorch is installed.
Tune CPU threads for OpenCV / torch host work without oversubscribing.
"""

from __future__ import annotations

import os
from functools import lru_cache


@lru_cache(maxsize=1)
def nvidia_gpu_present() -> bool:
    """True when an NVIDIA adapter is visible (driver / nvidia-smi)."""
    try:
        import shutil
        import subprocess

        if shutil.which("nvidia-smi") is None:
            return False
        r = subprocess.run(
            ["nvidia-smi", "-L"],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        return r.returncode == 0 and "GPU" in (r.stdout or "")
    except Exception:  # noqa: BLE001
        return False


def cuda_ready() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:  # noqa: BLE001
        return False


def configure_runtime(*, edge: bool = False) -> dict:
    """
    Configure OpenCV / torch for this machine.

    Laptop + CUDA: cudnn benchmark on, more OpenCV threads for resize/CLAHE.
    Edge/Pi: keep threads low so the ARM cores aren't oversubscribed.
    """
    import cv2

    info: dict = {
        "edge": bool(edge),
        "cuda": False,
        "device": "cpu",
        "gpu_name": "",
        "cv2_threads": 2,
        "torch_threads": 2,
    }

    if edge:
        cv2.setNumThreads(2)
        try:
            import torch

            torch.set_num_threads(2)
        except Exception:  # noqa: BLE001
            pass
        return info

    # Laptop / desktop
    cpus = max(1, int(os.cpu_count() or 4))
    cv_threads = max(4, min(8, cpus // 2))
    torch_threads = max(4, min(8, cpus // 2))
    cv2.setNumThreads(cv_threads)
    info["cv2_threads"] = cv_threads

    try:
        import torch

        torch.set_num_threads(torch_threads)
        info["torch_threads"] = torch_threads
        if torch.cuda.is_available():
            info["cuda"] = True
            info["device"] = "0"
            try:
                info["gpu_name"] = str(torch.cuda.get_device_name(0))
            except Exception:  # noqa: BLE001
                info["gpu_name"] = "CUDA"
            # Stable input sizes (stereo pair) — pick fastest conv algorithms
            torch.backends.cudnn.benchmark = True
            try:
                torch.set_float32_matmul_precision("high")
            except Exception:  # noqa: BLE001
                pass
    except Exception:  # noqa: BLE001
        pass

    return info


def warn_cpu_torch_with_nvidia() -> None:
    """Loud hint when the machine has a GPU but this Python has CPU-only torch."""
    if cuda_ready() or not nvidia_gpu_present():
        return
    print(
        "\n"
        "  *** GPU DETECTED BUT PYTORCH IS CPU-ONLY ***\n"
        "  Hawkeye cannot use your NVIDIA card until you install the CUDA build:\n"
        "    .\\.venv\\Scripts\\python.exe -m pip uninstall -y torch torchvision\n"
        "    .\\.venv\\Scripts\\python.exe -m pip install torch torchvision "
        "--index-url https://download.pytorch.org/whl/cu124\n"
        "  Always run via .venv (not system Python).\n"
    )


def describe_compute(info: dict | None = None) -> str:
    """One-line banner for startup logs."""
    if info is None:
        info = {}
    if info.get("cuda"):
        name = info.get("gpu_name") or "CUDA"
        return (
            f"CUDA:0  {name}  ·  cv2×{info.get('cv2_threads', '?')}  "
            f"torch×{info.get('torch_threads', '?')}"
        )
    if nvidia_gpu_present():
        return (
            f"CPU only (NVIDIA present — reinstall CUDA torch)  ·  "
            f"cv2×{info.get('cv2_threads', '?')}"
        )
    return f"CPU  ·  cv2×{info.get('cv2_threads', '?')}"
