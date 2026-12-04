from __future__ import annotations

import os
import platform
import random
import subprocess

import numpy as np
import torch


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, PyTorch and CUDA for reproducible runs."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def get_git_commit(short: bool = True) -> str:
    """Return the current git commit, or ``"unknown"`` outside a repository."""
    command = ["git", "rev-parse", "--short", "HEAD"]
    if not short:
        command = ["git", "rev-parse", "HEAD"]
    try:
        return subprocess.check_output(
            command,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def get_env_info() -> dict[str, str]:
    """Collect runtime information recorded next to every run."""
    cuda_available = torch.cuda.is_available()
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_available": str(cuda_available),
        "cuda_version": torch.version.cuda or "none",
        "gpu": torch.cuda.get_device_name(0) if cuda_available else "cpu",
        "git_commit": get_git_commit(short=False),
    }
