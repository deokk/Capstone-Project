"""Shared PyTorch runtime helpers for local and server training."""

import os
import platform
import random

import numpy as np
import torch


DEVICE_CHOICES = ("auto", "cpu", "cuda")


def resolve_device(requested):
    """Resolve a device option and fail clearly when CUDA is unavailable."""
    if requested not in DEVICE_CHOICES:
        raise ValueError(f"device must be one of {DEVICE_CHOICES}, got {requested!r}")
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested, but this PyTorch installation cannot access a CUDA GPU. "
            "Check the NVIDIA driver and install a CUDA-enabled PyTorch build."
        )
    return torch.device(requested)


def seed_everything(seed):
    """Seed Python, NumPy, and PyTorch for repeatable training runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def dataloader_kwargs(device, seed):
    """Return reproducible DataLoader options with pinned CUDA host memory."""
    generator = torch.Generator()
    generator.manual_seed(seed)
    return {"generator": generator, "pin_memory": device.type == "cuda"}


def move_batch(batch, device):
    """Move a tensor to the selected device."""
    return batch.to(device, non_blocking=device.type == "cuda")


def runtime_details(device):
    """Return serializable runtime information for checkpoints and metadata."""
    details = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "device": str(device),
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }
    if device.type == "cuda":
        details["gpu_name"] = torch.cuda.get_device_name(device)
    return details


def print_runtime(device):
    details = runtime_details(device)
    print(f"Training device: {details['device']}")
    if device.type == "cuda":
        print(f"GPU: {details['gpu_name']} (CUDA {details['cuda_version']})")
    else:
        print("CUDA is not used for this run.")
