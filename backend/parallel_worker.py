"""Standalone worker process for zero-CLI MAGI-2 multi-GPU execution inside ComfyUI.

Spawned by ParallelWorkerPool via subprocess.Popen so that:
1. NCCL_* and PYTORCH_CUDA_ALLOC_CONF env vars take effect BEFORE libtorch/CUDA load.
2. ComfyUI's hyphenated custom-node module name never breaks multiprocessing pickle/import.
3. Hard parent crashes cleanly terminate child workers via PR_SET_PDEATHSIG on Linux.
"""
from __future__ import annotations

import argparse
import ctypes
from datetime import timedelta
import logging
from multiprocessing.connection import Client
import os
from pathlib import Path
import signal
import sys
import threading
import traceback
from typing import Optional

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


class _WorkerCancelled(BaseException):
    """Raised inside a worker when the parent signals cancellation."""


def _enable_parent_death_signal() -> None:
    """Best-effort Linux PR_SET_PDEATHSIG so workers exit if ComfyUI is SIGKILLed."""
    if not sys.platform.startswith("linux"):
        return
    try:
        libc = ctypes.CDLL("libc.so.6")
        PR_SET_PDEATHSIG = 1
        libc.prctl(PR_SET_PDEATHSIG, signal.SIGTERM)
    except Exception:
        pass


def _file_signature(root: Path, files: list[Path], dense_overlay: Optional[Path] = None) -> tuple:
    from backend.dense_overlay import overlay_identity

    def _id(p: Path):
        st = p.stat()
        return str(p), st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns
    return (_id(root / "model.safetensors.index.json"), tuple(_id(f) for f in files), overlay_identity(dense_overlay))


def main() -> int:
    parser = argparse.ArgumentParser(description="MAGI-2 distributed sampling worker")
    parser.add_argument("--ctrl-port", type=int, required=True)
    parser.add_argument("--authkey-hex", type=str, required=True)
    parser.add_argument("--rank", type=int, required=True)
    parser.add_argument("--world-size", type=int, required=True)
    parser.add_argument("--dist-backend", type=str, choices=("nccl", "gloo"), required=True)
    parser.add_argument("--gpu-id", type=int, default=-1)
    parser.add_argument("--timeout-s", type=int, default=600)
    args = parser.parse_args()

    _enable_parent_death_signal()
    logging.basicConfig(level=logging.INFO, format="[MAGI-2 rank %(process)d] %(message)s")

    # Import torch ONLY AFTER subprocess env vars (NCCL_*, PYTORCH_CUDA_ALLOC_CONF, etc.) are active.
    import torch
    import torch.distributed as dist

    from backend.dist_parallel import DistContext
    from backend.dist_stream import dist_sample_rank
    from backend.magi2_config import ModelConfig, MoEConfig, MHCConfig
    from backend.weights import Swap

    authkey = bytes.fromhex(args.authkey_hex)
    conn = Client(("127.0.0.1", args.ctrl_port), authkey=authkey)

    cancel_flag = threading.Event()
    cached_model = None
    cached_key = None
    dist_ctx = None

    def _send(msg: dict) -> None:
        try:
            conn.send(msg)
        except (BrokenPipeError, EOFError, OSError):
            pass

    def _check_cancel() -> None:
        if cancel_flag.is_set():
            raise _WorkerCancelled("Cancelled by ComfyUI")
        # Non-blocking poll for out-of-band cancel packet while executing
        try:
            if conn.poll(0.0):
                peek = conn.recv()
                if isinstance(peek, dict) and peek.get("op") in ("cancel", "shutdown"):
                    cancel_flag.set()
                    raise _WorkerCancelled("Cancelled by ComfyUI")
        except (EOFError, BrokenPipeError, OSError):
            cancel_flag.set()
            raise _WorkerCancelled("Parent connection closed")

    def _on_sigterm(signum, frame):
        cancel_flag.set()
        raise _WorkerCancelled(f"Signal {signum}")

    signal.signal(signal.SIGTERM, _on_sigterm)

    try:
        if args.dist_backend == "nccl":
            device = torch.device(f"cuda:{args.gpu_id}")
            torch.cuda.set_device(device)
            dist.init_process_group(
                backend="nccl",
                rank=args.rank,
                world_size=args.world_size,
                device_id=device,
                timeout=timedelta(seconds=args.timeout_s),
            )
        else:
            device = torch.device("cpu")
            dist.init_process_group(
                backend="gloo",
                rank=args.rank,
                world_size=args.world_size,
                timeout=timedelta(seconds=args.timeout_s),
            )

        dist_ctx = DistContext(
            world_size=args.world_size,
            rank=args.rank,
            local_rank=args.rank,
            device=device,
            quant_comm="none",
        )
        _send({"type": "ready", "rank": args.rank})

        while True:
            try:
                cmd = conn.recv()
            except (EOFError, OSError):
                break
            if not isinstance(cmd, dict):
                continue
            op = cmd.get("op")
            if op == "shutdown":
                break
            if op == "cancel":
                cancel_flag.clear()
                continue
            if op != "sample":
                continue

            cancel_flag.clear()
            try:
                root = Path(cmd["root"])
                files = [Path(p) for p in cmd["files"]]
                dense_overlay = Path(cmd["dense_overlay"]) if cmd.get("dense_overlay") else None
                swap = Swap(**cmd["swap"])
                inputs = torch.load(cmd["input_path"], map_location="cpu", weights_only=True)
                text = inputs["text"]
                first_frame = inputs.get("first_frame")
                cfg_override = None
                if cmd.get("arch_cfg_dict") is not None:
                    d = dict(cmd["arch_cfg_dict"])
                    if isinstance(d.get("moe_config"), dict):
                        d["moe_config"] = MoEConfig(**d["moe_config"])
                    if isinstance(d.get("mhc_config"), dict):
                        d["mhc_config"] = MHCConfig(**d["mhc_config"])
                    cfg_override = ModelConfig(**d)

                file_sig = _file_signature(root, files, dense_overlay)
                reuse_model = None
                if cached_model is not None and cached_key is not None:
                    prev_sig, prev_vram, prev_pin, prev_ram, prev_moe_only = cached_key
                    used_v, used_p, used_r = cached_model.cache.used_gib() if cached_model.cache else (0.0, 0.0, 0.0)
                    can_reuse = (
                        prev_sig == file_sig
                        and prev_moe_only == cmd["moe_only_host"]
                        and cmd["vram_budget_gb"] + 1e-6 >= used_v
                        and cmd["pinned_ram_gb"] + cmd["ram_budget_gb"] + 1e-6 >= used_p + used_r
                        and (cmd["vram_budget_gb"] - prev_vram) <= 1.0
                    )
                    if can_reuse:
                        reuse_model = cached_model
                    else:
                        cached_model.close()
                        cached_model.release_cache()
                        cached_model = None
                        cached_key = None
                cache_key = (
                    file_sig,
                    cmd["vram_budget_gb"],
                    cmd["pinned_ram_gb"],
                    cmd["ram_budget_gb"],
                    cmd["moe_only_host"],
                )

                def on_progress(done: int, total: int):
                    _send({"type": "progress", "rank": args.rank, "done": done, "total": total})

                video, audio, stats, retained = dist_sample_rank(
                    root=root,
                    swap=swap,
                    text=text,
                    width=cmd["width"],
                    height=cmd["height"],
                    seconds=cmd["seconds"],
                    fps=cmd["fps"],
                    steps=cmd["steps"],
                    seed=cmd["seed"],
                    dist_ctx=dist_ctx,
                    first_frame=first_frame,
                    files=files,
                    dense_overlay=dense_overlay,
                    cfg=cfg_override,
                    attn_backend=cmd["attn_backend"],
                    gemm_backend=cmd["gemm_backend"],
                    quant_comm=cmd["quant_comm"],
                    vram_budget_gb=cmd["vram_budget_gb"],
                    pinned_ram_gb=cmd["pinned_ram_gb"],
                    ram_budget_gb=cmd["ram_budget_gb"],
                    vram_reserve_gb=cmd["vram_reserve_gb"],
                    moe_only_host=cmd["moe_only_host"],
                    use_fused_ops=cmd["use_fused_ops"],
                    progress=on_progress,
                    interrupt=_check_cancel,
                    existing_model=reuse_model,
                    keep_model=bool(cmd.get("keep_cache", False)),
                )
                if retained is not None:
                    cached_model = retained
                    cached_key = cache_key
                else:
                    cached_model = None
                    cached_key = None

                if args.rank == 0:
                    torch.save({"video": video, "audio": audio}, cmd["output_path"])
                _send({"type": "done", "rank": args.rank, "stats": stats})
            except _WorkerCancelled:
                if cached_model is not None:
                    cached_model.close()
                    cached_model.release_cache()
                    cached_model = None
                    cached_key = None
                _send({"type": "cancelled", "rank": args.rank})
                break
            except BaseException:
                if cached_model is not None:
                    cached_model.close()
                    cached_model.release_cache()
                    cached_model = None
                    cached_key = None
                _send({"type": "error", "rank": args.rank, "traceback": traceback.format_exc()})
                break
    except _WorkerCancelled:
        pass
    except BaseException:
        _send({"type": "error", "rank": args.rank, "traceback": traceback.format_exc()})
        return 1
    finally:
        if cached_model is not None:
            try:
                cached_model.close()
                cached_model.release_cache()
            except Exception:
                pass
        if dist_ctx is not None:
            try:
                dist_ctx.clear_buffers()
            except Exception:
                pass
        if dist.is_initialized():
            try:
                dist.destroy_process_group()
            except Exception:
                pass
        try:
            conn.close()
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
