"""Automatic multi-GPU topology, kernel, NCCL safety, and RAM/VRAM planner for MAGI-2.

Designed so beginners never touch CLI flags or environment variables:
- Normalizes GPU counts to valid MAGI-2 divisors ({1, 2, 4, 8}) with plain-English warnings.
- Handles heterogeneous GPUs, <Ampere exclusion, Windows/no-NCCL 1-GPU fallback,
  8x GeForce dual-socket NCCL_P2P_DISABLE=1 protection, and Blackwell Ultra (sm_103) INT8 guard.
- Auto-partitions VRAM, pinned RAM, and pageable RAM per rank, and gracefully falls back to
  sharded SSD streaming (with actionable warnings) when total VRAM + RAM is smaller than the checkpoint.

Importing this module never initializes CUDA or probes GPUs eagerly.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
import logging
import math
import os
from pathlib import Path
import sys
from typing import Optional

from .memory import _STEP_GIB, _batch_limits, _floor_gib, activation_reserve
from .weights import Swap, _GIB, _available_ram

log = logging.getLogger(__name__)

VALID_WORLD_SIZES = (1, 2, 4, 8)
_AUTO_RAM_SENTINEL = 512
_AUTO_VRAM_SENTINEL = 256

_FORMAT_LABELS = {
    "nvfp4": "NVFP4",
    "int8_tensorwise": "INT8-ConvRot",
    "convrot_w4a4": "INT4-ConvRot",
    "asym_w4a8_int8": "W4A8-ConvRot",
    "swiglu_53_convrot": "SwiGLU-535",
    "lm5_bp_convrot": "SwiGLU-535",
    "bf16": "BF16",
}


@dataclass(frozen=True)
class GPUInfo:
    index: int
    name: str
    capability: tuple[int, int]
    total_vram_gib: float
    free_vram_gib: float

    @property
    def arch(self) -> int:
        return self.capability[0] * 10 + self.capability[1]


@dataclass(frozen=True)
class ParallelConfig:
    """User-facing multi-GPU settings (produced by MAGI2MultiGPU node)."""
    gpus: str = "auto"            # "auto", "1", "2", "4", "8"
    speed_mode: str = "fast"      # "fast" | "lossless"
    gpu_ids: str = ""             # optional comma-separated CUDA indices
    attn_backend: str = "auto"    # optional advanced override
    gemm_backend: str = "auto"    # optional advanced override
    quant_comm: str = "auto"      # optional advanced override

    def __post_init__(self):
        if str(self.gpus) not in ("auto", "1", "2", "4", "8"):
            raise ValueError(f"gpus must be 'auto', '1', '2', '4', or '8'; got {self.gpus!r}")
        if self.speed_mode not in ("fast", "lossless"):
            raise ValueError(f"speed_mode must be 'fast' or 'lossless'; got {self.speed_mode!r}")


@dataclass(frozen=True)
class ParallelPlan:
    """Fully resolved execution plan consumed by ParallelWorkerPool or single-GPU fallback."""
    world_size: int
    gpu_ids: tuple[int, ...]
    dist_backend: str                      # "nccl" | "gloo" | "none"
    use_v2_single_gpu: bool                # True when W==1 should still run V2 fast kernels
    attn_backend: str
    gemm_backend: str
    quant_comm: str
    use_fused_ops: bool
    swap: Swap
    vram_cache_gb: float                   # per-rank VRAM cache budget
    pinned_ram_gb: float                   # per-rank pinned RAM budget
    ram_cache_gb: float                    # per-rank pageable RAM budget
    vram_reserve_gb: float                 # per-rank VRAM safety reserve
    moe_only_host: bool
    partial_fit: bool
    ckpt_format: str
    ckpt_gib: float
    effective_usable_gib: float
    nccl_env: dict[str, str] = field(default_factory=dict)
    warnings: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()


def is_consumer_geforce(name: str) -> bool:
    """Return True for GeForce consumer GPUs (AD102/GB202/GA102) vs workstation/datacenter GPUs."""
    low = (name or "").lower()
    if any(
        tok in low
        for tok in (
            "rtx pro", "quadro", "tesla", "h100", "h200", "b100", "b200", "b300",
            "gb200", "a100", "a40", "a6000", "a5000", "a4500", "l40", "ada generation",
        )
    ):
        return False
    if "geforce" in low:
        return True
    return any(
        f"rtx {sku}" in low
        for sku in ("3050", "3060", "3070", "3080", "3090", "4060", "4070", "4080", "4090", "5060", "5070", "5080", "5090")
    )


def has_nvlink_hint(gpus: list[GPUInfo]) -> bool:
    """Detect high-bandwidth NVLink-class datacenter GPUs where BF16 comm is essentially free."""
    if not gpus:
        return False
    return all(
        any(tok in g.name.lower() for tok in ("sxm", "b200", "b300", "gb200"))
        for g in gpus
    )


def largest_valid_world_size(count: int) -> int:
    for w in (8, 4, 2, 1):
        if count >= w:
            return w
    return 1


def parse_gpu_ids(spec: str) -> Optional[list[int]]:
    text = (spec or "").strip()
    if not text:
        return None
    out: list[int] = []
    seen = set()
    for token in text.split(","):
        part = token.strip()
        if not part:
            continue
        try:
            idx = int(part)
        except ValueError as exc:
            raise ValueError(f"Invalid gpu_ids {spec!r}: expected comma-separated integers like '0,1,2,3'") from exc
        if idx < 0:
            raise ValueError(f"Invalid negative GPU index {idx} in gpu_ids {spec!r}")
        if idx not in seen:
            seen.add(idx)
            out.append(idx)
    return out or None


def probe_gpus() -> list[GPUInfo]:
    """Lazily inspect installed CUDA GPUs at execution time (NEVER call at module import time)."""
    import torch

    if not torch.cuda.is_available():
        return []
    gpus: list[GPUInfo] = []
    for idx in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(idx)
        try:
            free_b, total_b = torch.cuda.mem_get_info(idx)
        except RuntimeError:
            free_b = total_b = props.total_memory
        gpus.append(
            GPUInfo(
                index=idx,
                name=props.name,
                capability=(props.major, props.minor),
                total_vram_gib=total_b / _GIB,
                free_vram_gib=free_b / _GIB,
            )
        )
    return gpus


def probe_runtime_capabilities() -> dict[str, bool]:
    """Lazily inspect distributed & kernel availability at execution time."""
    import torch
    from .fast_attention import sage_capabilities

    sage = sage_capabilities()
    dist_avail = bool(torch.distributed.is_available())
    nccl_avail = bool(dist_avail and torch.distributed.is_nccl_available())
    return {
        "nccl": nccl_avail,
        "triton": sage["triton"],
        "sage_fp8_cuda": sage["fp8_cuda"],
        "sage_fp16_cuda": sage["fp16_cuda"],
    }


def per_rank_vram_reserve(tokens: int, world_size: int, *, retain: bool = False) -> float:
    """Conservative per-rank VRAM reserve for activations, NCCL slabs, and LayerMoEPrefetcher."""
    if world_size <= 1:
        return activation_reserve(tokens) + (4.0 if retain else 0.0)
    local_tokens = math.ceil(tokens / world_size)
    act_gib = local_tokens * 128.0 / (1024**2)
    base, floor_min = {
        8: (3.6, 4.5),
        4: (5.4, 7.0),
        2: (6.2, 9.5),
    }[world_size]
    raw = max(floor_min, base + act_gib) + (4.0 if retain else 0.0)
    return math.ceil(raw / _STEP_GIB) * _STEP_GIB


def _min_multi_gpu_activation_vram(tokens: int, world_size: int) -> float:
    local_tokens = math.ceil(tokens / world_size)
    base = {8: 4.0, 4: 5.0, 2: 6.0}[world_size]
    return base + local_tokens * 64.0 / (1024**2)


def _select_kernels(
    min_cap: tuple[int, int],
    world_size: int,
    ckpt_format: str,
    config: ParallelConfig,
    caps: dict[str, bool],
    nvlink: bool,
    warnings: list[str],
) -> tuple[str, str, str, bool]:
    """Select (attn_backend, gemm_backend, quant_comm, use_fused_ops) safely for the lowest participating arch."""
    major, minor = min_cap
    arch = major * 10 + minor
    is_b300 = major == 10 and minor >= 3
    triton_ok = bool(caps.get("triton", False))
    sage_fp8 = bool(caps.get("sage_fp8_cuda", False))
    sage_fp16 = bool(caps.get("sage_fp16_cuda", False))

    # Optional environment overrides for advanced users / benchmarking
    attn_req = os.environ.get("MAGI2_ATTN_BACKEND", config.attn_backend) or "auto"
    gemm_req = os.environ.get("MAGI2_GEMM_BACKEND", config.gemm_backend) or "auto"
    comm_req = os.environ.get("MAGI2_QUANT_COMM", config.quant_comm) or "auto"

    if is_b300:
        if config.speed_mode == "fast" and (attn_req == "auto" or gemm_req == "auto"):
            warnings.append(
                "Detected Blackwell Ultra (sm_103 / B300): automatically disabling INT8 Tensor Core fast paths "
                "(int8_w8a8 and INT8-QK SageAttention) to avoid the 24x INT8 throughput cliff on sm_103. "
                "Using FlashAttention-2 + BF16 cuBLAS instead."
            )
        attn = "fa2" if attn_req == "auto" else attn_req
        gemm = "cublas" if gemm_req == "auto" else gemm_req
        qcomm = "none" if comm_req == "auto" else comm_req
        return attn, gemm, qcomm, True

    if config.speed_mode == "lossless":
        attn = "fa2" if attn_req == "auto" else attn_req
        gemm = ("triton_v2" if (triton_ok and major >= 8) else "cublas") if gemm_req == "auto" else gemm_req
        qcomm = "none" if comm_req == "auto" else comm_req
        return attn, gemm, qcomm, False

    # Fast mode:
    if attn_req != "auto":
        attn = attn_req
        if attn == "sage_cuda_fp8" and arch < 89:
            warnings.append(
                f"sage_cuda_fp8 requires Ada/Hopper/Blackwell (sm_89+), but lowest GPU is sm_{arch}. "
                "Automatically stepping down to sage_cuda / sage_triton."
            )
            attn = "sage_cuda" if sage_fp16 else ("sage_triton" if triton_ok else "fa2")
    elif arch >= 89:
        if sage_fp8:
            attn = "sage_cuda_fp8"
        elif triton_ok:
            attn = "sage_triton"
        else:
            attn = "fa2"
    elif arch >= 80:
        if sage_fp16:
            attn = "sage_cuda"
        elif triton_ok:
            attn = "sage_triton"
        else:
            attn = "fa2"
    else:
        attn = "fa2"

    if gemm_req != "auto":
        gemm = gemm_req
    elif major >= 8 and triton_ok and ckpt_format in (
        "nvfp4", "int8_tensorwise", "asym_w4a8_int8", "swiglu_53_convrot", "lm5_bp_convrot",
    ):
        gemm = "int8_w8a8"
    elif major >= 8 and triton_ok:
        gemm = "triton_v2"
    else:
        gemm = "cublas"

    if comm_req != "auto":
        qcomm = comm_req
    elif world_size <= 1 or nvlink:
        qcomm = "none"
    else:
        qcomm = "int8"

    return attn, gemm, qcomm, True


def plan_parallel(
    config: ParallelConfig,
    swap: Swap,
    tokens: int,
    *,
    ckpt_bytes: int,
    ckpt_format: str = "nvfp4",
    gpus: Optional[list[GPUInfo]] = None,
    avail_ram_bytes: Optional[int] = None,
    caps: Optional[dict[str, bool]] = None,
    platform_name: Optional[str] = None,
    retain: bool = False,
    retained_ram_gib: float = 0.0,
    retained_vram_per_rank_gib: float = 0.0,
) -> ParallelPlan:
    """Compute a complete, safe, beginner-friendly multi-GPU (or fallback 1-GPU) execution plan."""
    warnings: list[str] = []
    notes: list[str] = []

    plat = platform_name or sys.platform
    all_gpus = probe_gpus() if gpus is None else list(gpus)
    runtime_caps = probe_runtime_capabilities() if caps is None else dict(caps)
    avail_ram_gib = (
        (_available_ram() if avail_ram_bytes is None else avail_ram_bytes) / _GIB
        + max(0.0, retained_ram_gib)
    )
    ckpt_gib = max(0.0, ckpt_bytes / _GIB)
    fmt_label = _FORMAT_LABELS.get(ckpt_format, ckpt_format)

    # 1. Select requested GPU indices and exclude < Ampere (< sm_80)
    requested_ids = parse_gpu_ids(config.gpu_ids)
    by_id = {g.index: g for g in all_gpus}
    if requested_ids is not None:
        candidates = []
        for idx in requested_ids:
            if idx not in by_id:
                warnings.append(f"Requested GPU index {idx} was not found among {len(all_gpus)} CUDA device(s); skipping it.")
            else:
                candidates.append(by_id[idx])
    else:
        candidates = list(all_gpus)

    eligible: list[GPUInfo] = []
    for g in candidates:
        if g.capability[0] < 8:
            warnings.append(
                f"Skipping GPU {g.index} ({g.name}, compute capability {g.capability[0]}.{g.capability[1]}): "
                "MAGI-2 requires NVIDIA Ampere (8.0) or newer."
            )
        else:
            eligible.append(g)

    # 2. Normalize requested world size to a valid divisor of 8 ({1, 2, 4, 8})
    n_elig = len(eligible)
    if config.gpus == "1":
        target_w = 1
    elif config.gpus == "auto":
        target_w = largest_valid_world_size(n_elig)
        if n_elig > 0 and target_w != n_elig:
            warnings.append(
                f"Found {n_elig} eligible Ampere+ GPUs. MAGI-2 requires 1, 2, 4, or 8 GPUs "
                f"(divisors of its 8 attention KV heads), so using {target_w} GPUs automatically."
            )
    else:
        req_w = int(config.gpus)
        if n_elig >= req_w:
            target_w = req_w
        else:
            target_w = largest_valid_world_size(n_elig)
            warnings.append(
                f"Requested {req_w} GPUs, but only {n_elig} eligible Ampere+ GPU(s) are available. "
                f"Automatically stepping down to {target_w} GPU(s)."
            )

    # 3. Platform & NCCL guard (Windows / non-NCCL -> graceful 1-GPU fallback)
    if target_w > 1 and (plat == "win32" or not runtime_caps.get("nccl", False)):
        reason = "Windows does not support PyTorch NCCL" if plat == "win32" else "PyTorch NCCL is unavailable in this environment"
        warnings.append(
            f"Multi-GPU CUDA parallelism requires Linux with NCCL ({reason}). "
            "Automatically falling back to 1-GPU streaming."
        )
        target_w = 1

    selected = eligible[:target_w] if eligible else []

    # 4. Heterogeneous GPU check + minimum capability / VRAM across selected GPUs
    if len(selected) > 1:
        caps_set = {g.capability for g in selected}
        vrams = [g.total_vram_gib for g in selected]
        if len(caps_set) > 1 or (max(vrams) - min(vrams) > 2.0):
            min_g = min(selected, key=lambda g: g.total_vram_gib)
            min_c = min(selected, key=lambda g: g.capability).capability
            warnings.append(
                "Heterogeneous GPUs detected ("
                + ", ".join(f"GPU {g.index}: {g.name} {g.total_vram_gib:.0f} GiB sm_{g.arch}" for g in selected)
                + f"). Capping per-GPU VRAM cache to {min_g.total_vram_gib:.1f} GiB and selecting kernels for sm_{min_c[0]}{min_c[1]}."
            )

    # 5. Low-VRAM multi-GPU safety check -> reduce batches or fall back to 1-GPU streaming
    min_free_vram = (
        min(g.free_vram_gib for g in selected) + max(0.0, retained_vram_per_rank_gib)
        if selected
        else 0.0
    )
    if target_w > 1 and min_free_vram < _min_multi_gpu_activation_vram(tokens, target_w):
        warnings.append(
            f"Available VRAM on the smallest participating GPU ({min_free_vram:.1f} GiB) is too tight for "
            f"{target_w}-GPU activations + NCCL buffers at {tokens:,} tokens. "
            "Automatically falling back to 1-GPU low-VRAM streaming."
        )
        target_w = 1
        selected = eligible[:1] if eligible else []
        min_free_vram = (
            selected[0].free_vram_gib + max(0.0, retained_vram_per_rank_gib)
            if selected
            else 0.0
        )

    # 6. Select kernels based on lowest compute capability in participating set
    min_cap = min((g.capability for g in selected), default=(0, 0))
    nvlink = has_nvlink_hint(selected) if target_w > 1 else False
    attn_backend, gemm_backend, quant_comm, use_fused_ops = _select_kernels(
        min_cap, target_w, ckpt_format, config, runtime_caps, nvlink, warnings
    )
    if min_cap == (12, 0) and ckpt_format == "nvfp4" and config.speed_mode == "fast":
        notes.append(
            "RTX 50-series (sm_120) + NVFP4: using verified fused NVFP4->INT8 W8A8 Tensor Core path "
            "(native sm_120 FP4 MMA hook stays disabled by default until verified on hardware)."
        )

    # 7. NCCL safety environment variables
    nccl_env: dict[str, str] = {}
    if target_w > 1:
        nccl_env["NCCL_IB_DISABLE"] = os.environ.get("NCCL_IB_DISABLE", "1")
        nccl_env["NCCL_CUMEM_ENABLE"] = os.environ.get("NCCL_CUMEM_ENABLE", "0")
        nccl_env["PYTORCH_CUDA_ALLOC_CONF"] = os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        if target_w == 8 and any(is_consumer_geforce(g.name) for g in selected):
            nccl_env["NCCL_P2P_DISABLE"] = os.environ.get("NCCL_P2P_DISABLE", "1")
            if nccl_env["NCCL_P2P_DISABLE"] == "1":
                notes.append(
                    "8x GeForce consumer GPUs detected: automatically enabling NCCL_P2P_DISABLE=1 (host SHM) "
                    "to prevent dual-socket PCIe P2P deadlocks."
                )

    # 8. VRAM & Host RAM auto-partitioning
    reserve_gib = per_rank_vram_reserve(tokens, target_w, retain=retain)
    local_tokens = math.ceil(tokens / target_w)
    explicit_vram_cap = None if swap.vram_cache_gb >= _AUTO_VRAM_SENTINEL else float(swap.vram_cache_gb)
    explicit_ram_cap = None if swap.ram_cache_gb >= _AUTO_RAM_SENTINEL else float(swap.ram_cache_gb)

    if target_w > 1:
        if min_free_vram < 10.0:
            per_rank_vram = 0.0
        else:
            per_rank_vram = _floor_gib(min(min_free_vram * 0.85, max(0.0, min_free_vram - reserve_gib)))
    else:
        if min_free_vram < 13.0:
            per_rank_vram = 0.0
        else:
            raw_v = _floor_gib(min(min_free_vram * 0.83, max(0.0, min_free_vram - reserve_gib)))
            per_rank_vram = min(raw_v, _floor_gib(min_free_vram / 2.0)) if min_free_vram < 40.0 else raw_v

    if explicit_vram_cap is not None:
        per_rank_vram = _floor_gib(min(per_rank_vram, explicit_vram_cap))

    spare_vram = min_free_vram - per_rank_vram - local_tokens * 112.0 / (1024**2)
    eff_experts, eff_chunk = _batch_limits(min_free_vram, spare_vram, local_tokens)
    planned_swap = replace(
        swap,
        experts_per_batch=min(eff_experts, swap.experts_per_batch),
        token_chunk=min(eff_chunk, swap.token_chunk),
        vram_cache_gb=per_rank_vram,
    )

    os_reserve = max(12.0, min(avail_ram_gib * 0.12, 24.0)) if avail_ram_gib >= 20.0 else max(8.0, avail_ram_gib * 0.5)
    usable_ram = _floor_gib(max(0.0, avail_ram_gib - os_reserve))
    if explicit_ram_cap is not None:
        usable_ram = _floor_gib(min(usable_ram, explicit_ram_cap))

    moe_only_host = bool(target_w >= 2 and ckpt_gib > 80.0)
    total_vram_cache = target_w * per_rank_vram
    effective_usable = total_vram_cache + usable_ram
    needed_host = max(0.0, ckpt_gib - total_vram_cache)
    partial_fit = bool(ckpt_gib > 1.0 and effective_usable < ckpt_gib * 0.98)

    if explicit_ram_cap == 0.0 or usable_ram <= 0.0 or needed_host <= 0.0:
        per_rank_pinned = 0.0
        per_rank_pageable = 0.0
    else:
        target_total_host = usable_ram if partial_fit else min(usable_ram, needed_host * 1.12)
        max_total_pinned = _floor_gib(
            min(usable_ram * 0.72, max(0.0, avail_ram_gib - max(24.0, avail_ram_gib * 0.25)))
        )
        per_rank_host = _floor_gib(target_total_host / target_w)
        per_rank_pinned = _floor_gib(min(per_rank_host, max_total_pinned / target_w))
        per_rank_pageable = _floor_gib(max(0.0, per_rank_host - per_rank_pinned))

    planned_swap = replace(planned_swap, ram_cache_gb=_floor_gib(per_rank_pinned + per_rank_pageable))

    if partial_fit:
        spill_gib = max(0.0, ckpt_gib - effective_usable)
        advice = ""
        if ckpt_format in ("int8_tensorwise", "bf16") and effective_usable >= 240.0:
            advice = (
                " Tip: Switching to MAGI-2-SwiGLU-535 (~256.8 GiB), MAGI-2-NVFP4 (~253.6 GiB) or "
                "MAGI-2-INT4-ConvRot (~228 GiB) will fit completely in memory with zero SSD streaming after step 1."
            )
        else:
            advice = (
                " Tip: Keep the checkpoint on a fast NVMe SSD, close other memory-heavy apps, "
                "or add more system RAM / GPUs to avoid SSD streaming on steps 2+."
            )
        warnings.append(
            f"Checkpoint {fmt_label} ({ckpt_gib:.1f} GiB) exceeds available usable VRAM + RAM "
            f"({effective_usable:.1f} GiB = {total_vram_cache:.1f} GiB VRAM across {target_w} GPU(s) + "
            f"{usable_ram:.1f} GiB RAM). Automatically falling back to sharded SSD streaming for the "
            f"remaining ~{spill_gib:.1f} GiB (slower after step 1, still reading only 1/{target_w} of experts per GPU)."
            + advice
        )

    use_v2_single = bool(
        target_w == 1
        and selected
        and config.speed_mode == "fast"
        and min_free_vram >= 13.0
    )

    return ParallelPlan(
        world_size=target_w,
        gpu_ids=tuple(g.index for g in selected),
        dist_backend="nccl" if target_w > 1 else "none",
        use_v2_single_gpu=use_v2_single,
        attn_backend=attn_backend,
        gemm_backend=gemm_backend,
        quant_comm=quant_comm,
        use_fused_ops=use_fused_ops,
        swap=planned_swap,
        vram_cache_gb=per_rank_vram,
        pinned_ram_gb=per_rank_pinned,
        ram_cache_gb=per_rank_pageable,
        vram_reserve_gb=reserve_gib,
        moe_only_host=moe_only_host,
        partial_fit=partial_fit,
        ckpt_format=ckpt_format,
        ckpt_gib=ckpt_gib,
        effective_usable_gib=effective_usable,
        nccl_env=nccl_env,
        warnings=tuple(warnings),
        notes=tuple(notes),
    )


def notify_user(plan: ParallelPlan) -> None:
    """Log the resolved plan, warnings, and emit non-blocking ComfyUI UI notifications when available."""
    log.info(
        "MAGI-2 parallel plan: W=%d (GPUs=%s), format=%s (%.1f GiB), attn=%s, gemm=%s, comm=%s, "
        "per-rank cache=(%.1fG VRAM, %.1fG pinned, %.1fG RAM), partial_fit=%s",
        plan.world_size,
        list(plan.gpu_ids),
        _FORMAT_LABELS.get(plan.ckpt_format, plan.ckpt_format),
        plan.ckpt_gib,
        plan.attn_backend,
        plan.gemm_backend,
        plan.quant_comm,
        plan.vram_cache_gb,
        plan.pinned_ram_gb,
        plan.ram_cache_gb,
        plan.partial_fit,
    )
    for note in plan.notes:
        log.info("MAGI-2: %s", note)
    for msg in plan.warnings:
        log.warning("MAGI-2: %s", msg)
    if not plan.warnings:
        return
    try:
        import server  # type: ignore

        ps = getattr(server, "PromptServer", None)
        inst = getattr(ps, "instance", None) if ps is not None else None
        if inst is not None and hasattr(inst, "send_sync"):
            inst.send_sync("magi2.warning", {"messages": list(plan.warnings)})
    except Exception:
        pass
