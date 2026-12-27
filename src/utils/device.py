from contextlib import nullcontext
from dataclasses import dataclass
import os
import torch
import torch.distributed as dist


@dataclass
class DeviceConfig:
    device: torch.device
    precision: str  # "fp32" | "fp16" | "bf16"
    distributed: bool = False
    rank: int = 0
    local_rank: int = 0
    world_size: int = 1


def is_distributed() -> bool:
    return dist.is_available() and dist.is_initialized()


def get_rank() -> int:
    return dist.get_rank() if is_distributed() else 0


def get_world_size() -> int:
    return dist.get_world_size() if is_distributed() else 1


def is_main_process() -> bool:
    return get_rank() == 0


def get_device(requested: str = "auto") -> torch.device:
    requested = (requested or "auto").lower()
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(requested)


def init_distributed(requested_device: str = "auto", precision: str = "auto") -> DeviceConfig:
    """Initialize DDP automatically when launched with torchrun, otherwise single-device."""
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))

    if world_size > 1:
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend, init_method="env://")
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            device = torch.device(f"cuda:{local_rank}")
        else:
            device = torch.device("cpu")
        distributed = True
    else:
        device = get_device(requested_device)
        distributed = False

    resolved_precision = _resolve_precision(device, precision)
    return DeviceConfig(
        device=device,
        precision=resolved_precision,
        distributed=distributed,
        rank=rank,
        local_rank=local_rank,
        world_size=world_size,
    )


def _resolve_precision(device: torch.device, precision: str) -> str:
    precision = (precision or "auto").lower()
    if precision == "auto":
        if device.type == "cuda":
            # Only use bf16 on Ampere+ GPUs (sm >= 8.0) with native BF16 Tensor Cores;
            # Turing (T4, sm_75) and Pascal (P100, sm_60) are ~3x faster in fp16.
            major, _ = torch.cuda.get_device_capability(device)
            return "bf16" if (major >= 8 and torch.cuda.is_bf16_supported()) else "fp16"
        # MPS and CPU are safest and most consistent in fp32 for small benchmarks
        return "fp32"
    if precision == "bf16" and device.type == "cuda" and not torch.cuda.is_bf16_supported():
        return "fp16"
    if precision == "fp16" and device.type == "cpu":
        return "fp32"
    return precision


def autocast_context(device: torch.device, precision: str):
    if precision == "fp32":
        return nullcontext()
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    if device.type in ("cuda", "cpu", "mps"):
        return torch.amp.autocast(device_type=device.type, dtype=dtype)
    return nullcontext()


def make_grad_scaler(device: torch.device, precision: str) -> torch.amp.GradScaler:
    enabled = (device.type == "cuda") and (precision == "fp16")
    return torch.amp.GradScaler("cuda", enabled=enabled)
