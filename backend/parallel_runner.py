"""Zero-CLI multi-GPU worker pool, warm session manager, and unified sampling entrypoint.

Spawns W worker subprocesses on 127.0.0.1:<ephemeral_port> directly from standard ComfyUI
(`python main.py`), relays per-layer progress to ComfyUI's ProgressBar, cancels cleanly
without leaving orphan GPU processes, and optionally retains warm sharded caches across clips.
Importing this module never initializes CUDA.
"""
from __future__ import annotations

import atexit
from dataclasses import asdict
import logging
from multiprocessing.connection import Listener
import os
from pathlib import Path
import secrets
import socket
import subprocess
import sys
import tempfile
from threading import Lock
import time
from typing import Callable, Optional
import weakref

import torch

from .dense_overlay import overlay_extra_bytes
from .dist_parallel import DistContext
from .dist_stream import dist_sample_rank
from .parallel_plan import ParallelConfig, ParallelPlan, notify_user, plan_parallel
from .sharded_weights import detect_checkpoint_format
from .weights import Swap, inspect_checkpoint

log = logging.getLogger(__name__)

_WORKER_SCRIPT = Path(__file__).with_name("parallel_worker.py")
_LIVE_POOLS: set[weakref.ref] = set()
_LIVE_POOLS_LOCK = Lock()


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        return int(s.getsockname()[1])


def _shutdown_all_live_pools() -> None:
    with _LIVE_POOLS_LOCK:
        refs = list(_LIVE_POOLS)
    for ref in refs:
        pool = ref()
        if pool is not None:
            try:
                pool.close()
            except Exception:
                pass


atexit.register(_shutdown_all_live_pools)


def _child_pythonpath() -> str:
    entries: list[str] = [str(Path(__file__).resolve().parents[1])]
    existing = os.environ.get("PYTHONPATH", "")
    if existing:
        entries.extend(p for p in existing.split(os.pathsep) if p)
    for p in sys.path:
        if p and p not in entries:
            entries.append(p)
    return os.pathsep.join(entries)


class ParallelWorkerPool:
    """Lifecycle manager for W spawned MAGI-2 distributed workers."""

    def __init__(
        self,
        world_size: int,
        gpu_ids: tuple[int, ...],
        *,
        dist_backend: str = "nccl",
        env_overrides: Optional[dict[str, str]] = None,
        startup_timeout_s: float = 120.0,
    ) -> None:
        if world_size not in (2, 4, 8):
            raise ValueError(f"ParallelWorkerPool requires world_size in (2, 4, 8), got {world_size}")
        self.world_size = world_size
        self.gpu_ids = tuple(gpu_ids)
        self.dist_backend = dist_backend
        self.env_overrides = dict(env_overrides or {})
        self.startup_timeout_s = startup_timeout_s

        self._procs: list[subprocess.Popen] = []
        self._conns: dict[int, object] = {}
        self._listener: Optional[Listener] = None
        self._closed = False
        self._started = False

        ref = weakref.ref(self)
        with _LIVE_POOLS_LOCK:
            _LIVE_POOLS.add(ref)
        self._weak_ref = ref
        self._finalizer = weakref.finalize(self, self._cleanup_static, self._procs, self._conns)

    @staticmethod
    def _cleanup_static(procs: list[subprocess.Popen], conns: dict) -> None:
        for conn in list(conns.values()):
            try:
                conn.close()
            except Exception:
                pass
        conns.clear()
        for proc in list(procs):
            if proc.poll() is None:
                try:
                    proc.terminate()
                except Exception:
                    pass
        deadline = time.monotonic() + 1.5
        for proc in list(procs):
            if proc.poll() is None:
                rem = max(0.0, deadline - time.monotonic())
                try:
                    proc.wait(timeout=rem)
                except subprocess.TimeoutExpired:
                    try:
                        proc.kill()
                        proc.wait(timeout=1.0)
                    except Exception:
                        pass
        procs.clear()

    @property
    def alive(self) -> bool:
        return (
            self._started
            and not self._closed
            and len(self._procs) == self.world_size
            and all(p.poll() is None for p in self._procs)
        )

    def start(self, interrupt: Callable[[], None] = lambda: None) -> None:
        if self._started:
            return
        authkey = secrets.token_bytes(32)
        self._listener = Listener(("127.0.0.1", 0), authkey=authkey)
        ctrl_port = int(self._listener.address[1])
        master_port = _find_free_port()

        base_env = os.environ.copy()
        base_env["PYTHONPATH"] = _child_pythonpath()
        base_env["MASTER_ADDR"] = "127.0.0.1"
        base_env["MASTER_PORT"] = str(master_port)
        base_env["WORLD_SIZE"] = str(self.world_size)
        if self.dist_backend == "gloo":
            base_env.setdefault("GLOO_SOCKET_IFNAME", "lo")
        base_env.update(self.env_overrides)

        try:
            for r in range(self.world_size):
                env = base_env.copy()
                env["RANK"] = str(r)
                env["LOCAL_RANK"] = str(r)
                gpu_id = self.gpu_ids[r] if r < len(self.gpu_ids) else -1
                cmd = [
                    sys.executable,
                    str(_WORKER_SCRIPT),
                    "--ctrl-port", str(ctrl_port),
                    "--authkey-hex", authkey.hex(),
                    "--rank", str(r),
                    "--world-size", str(self.world_size),
                    "--dist-backend", self.dist_backend,
                    "--gpu-id", str(gpu_id),
                ]
                proc = subprocess.Popen(cmd, env=env)
                self._procs.append(proc)

            # Accept connections from all W workers and wait for "ready"
            sock = getattr(getattr(self._listener, "_listener", None), "_socket", None)
            if sock is not None:
                sock.settimeout(0.2)
            raw_conns = []
            deadline = time.monotonic() + self.startup_timeout_s
            while len(raw_conns) < self.world_size:
                interrupt()
                self._check_worker_health()
                if time.monotonic() > deadline:
                    raise TimeoutError(f"Timed out waiting for {self.world_size} MAGI-2 workers to connect")
                try:
                    raw_conns.append(self._listener.accept())
                except socket.timeout:
                    continue

            ready = set()
            while len(ready) < self.world_size:
                interrupt()
                self._check_worker_health()
                if time.monotonic() > deadline:
                    raise TimeoutError("Timed out waiting for MAGI-2 workers to initialize distributed group")
                for c in raw_conns:
                    if c.poll(0.05):
                        msg = c.recv()
                        mtype = msg.get("type")
                        if mtype == "ready":
                            rk = int(msg["rank"])
                            self._conns[rk] = c
                            ready.add(rk)
                        elif mtype == "error":
                            raise RuntimeError(f"MAGI-2 worker rank {msg.get('rank')} failed on startup:\n{msg.get('traceback')}")
            self._started = True
        except BaseException:
            self.close(force=True)
            raise
        finally:
            if self._listener is not None:
                try:
                    self._listener.close()
                except Exception:
                    pass
                self._listener = None

    def _check_worker_health(self) -> None:
        for r, proc in enumerate(self._procs):
            rc = proc.poll()
            if rc is not None:
                raise RuntimeError(f"MAGI-2 worker rank {r} exited unexpectedly with code {rc}")

    def run_sample(
        self,
        *,
        root: Path,
        files: list[Path],
        swap: Swap,
        text: torch.Tensor,
        width: int,
        height: int,
        seconds: float,
        fps: float,
        steps: int,
        seed: int,
        plan: ParallelPlan,
        first_frame: Optional[torch.Tensor] = None,
        arch_cfg=None,
        keep_cache: bool = False,
        dense_overlay: Optional[Path] = None,
        progress: Callable[[int, int], None] = lambda done, total: None,
        interrupt: Callable[[], None] = lambda: None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict]:
        if not self.alive:
            self.start(interrupt=interrupt)

        with tempfile.TemporaryDirectory(prefix="magi2_dist_") as tmpdir:
            tmp = Path(tmpdir)
            input_path = tmp / "inputs.pt"
            output_path = tmp / "outputs.pt"
            payload = {"text": text.detach().cpu()}
            if first_frame is not None:
                payload["first_frame"] = first_frame.detach().cpu()
            torch.save(payload, input_path)

            arch_dict = None
            if arch_cfg is not None:
                arch_dict = arch_cfg.model_dump() if hasattr(arch_cfg, "model_dump") else asdict(arch_cfg)

            cmd = {
                "op": "sample",
                "root": str(root),
                "files": [str(p) for p in files],
                "swap": asdict(swap),
                "input_path": str(input_path),
                "output_path": str(output_path),
                "width": int(width),
                "height": int(height),
                "seconds": float(seconds),
                "fps": float(fps),
                "steps": int(steps),
                "seed": int(seed),
                "attn_backend": plan.attn_backend,
                "gemm_backend": plan.gemm_backend,
                "quant_comm": plan.quant_comm,
                "vram_budget_gb": float(plan.vram_cache_gb),
                "pinned_ram_gb": float(plan.pinned_ram_gb),
                "ram_budget_gb": float(plan.ram_cache_gb),
                "vram_reserve_gb": float(plan.vram_reserve_gb),
                "moe_only_host": bool(plan.moe_only_host),
                "use_fused_ops": bool(plan.use_fused_ops),
                "keep_cache": bool(keep_cache),
                "dense_overlay": str(dense_overlay) if dense_overlay is not None else None,
                "arch_cfg_dict": arch_dict,
            }
            for r in range(self.world_size):
                self._conns[r].send(cmd)

            done_ranks: set[int] = set()
            rank0_stats: dict = {}
            try:
                while len(done_ranks) < self.world_size:
                    interrupt()
                    progressed = False
                    for r in range(self.world_size):
                        if r in done_ranks:
                            continue
                        conn = self._conns[r]
                        while conn.poll(0.0):
                            progressed = True
                            try:
                                msg = conn.recv()
                            except (EOFError, OSError) as exc:
                                raise RuntimeError(f"MAGI-2 worker rank {r} disconnected unexpectedly") from exc
                            mtype = msg.get("type")
                            if mtype == "progress":
                                progress(int(msg["done"]), int(msg["total"]))
                            elif mtype == "done":
                                done_ranks.add(r)
                                if r == 0:
                                    rank0_stats = msg.get("stats", {})
                            elif mtype == "error":
                                raise RuntimeError(
                                    f"MAGI-2 worker rank {msg.get('rank')} failed:\n{msg.get('traceback')}"
                                )
                            elif mtype == "cancelled":
                                raise InterruptedError("MAGI-2 worker cancelled")
                    if not progressed:
                        self._check_worker_health()
                        time.sleep(0.05)

                result = torch.load(output_path, map_location="cpu", weights_only=True)
                return result["video"], result["audio"], rank0_stats
            except BaseException:
                # Immediately signal cancel and tear down all workers cleanly (zero orphan GPU workers!)
                for conn in list(self._conns.values()):
                    try:
                        conn.send({"op": "cancel"})
                    except Exception:
                        pass
                self.close(force=True)
                raise

    def close(self, *, force: bool = False) -> None:
        if self._closed:
            return
        self._closed = True
        with _LIVE_POOLS_LOCK:
            _LIVE_POOLS.discard(self._weak_ref)
        if not force:
            for conn in list(self._conns.values()):
                try:
                    conn.send({"op": "shutdown"})
                except Exception:
                    pass
            deadline = time.monotonic() + 3.0
            for proc in list(self._procs):
                if proc.poll() is None:
                    rem = max(0.0, deadline - time.monotonic())
                    try:
                        proc.wait(timeout=rem)
                    except subprocess.TimeoutExpired:
                        pass
        self._cleanup_static(self._procs, self._conns)
        self._finalizer.detach()


class ParallelSession:
    """Loader-owned persistent multi-GPU session for warm cross-clip sharded cache reuse."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._pool: Optional[ParallelWorkerPool] = None
        self._pool_key: Optional[tuple] = None
        self._retained_ram_gib: float = 0.0
        self._retained_vram_per_rank_gib: float = 0.0
        self._single_session = None

    def single_gpu_session(self):
        if self._single_session is None:
            from .session import WeightSession
            self._single_session = WeightSession()
        return self._single_session

    def retained_memory(self) -> tuple[float, float]:
        if self._pool is None or not self._pool.alive:
            return 0.0, 0.0
        return self._retained_ram_gib, self._retained_vram_per_rank_gib

    def acquire_pool(self, plan: ParallelPlan, *, interrupt: Callable[[], None] = lambda: None) -> ParallelWorkerPool:
        key = (plan.world_size, plan.gpu_ids, plan.dist_backend, tuple(sorted(plan.nccl_env.items())))
        if self._pool is not None and (not self._pool.alive or self._pool_key != key):
            self.close()
        if self._pool is None:
            self._pool = ParallelWorkerPool(
                plan.world_size,
                plan.gpu_ids,
                dist_backend=plan.dist_backend,
                env_overrides=plan.nccl_env,
            )
            self._pool_key = key
            self._pool.start(interrupt=interrupt)
        return self._pool

    def record_usage(self, stats: dict) -> None:
        steps = stats.get("steps") or []
        if steps:
            last = steps[-1]
            ws = max(1, int(stats.get("world_size", 1)))
            self._retained_vram_per_rank_gib = float(last.get("cache_vram_gib", 0.0))
            self._retained_ram_gib = ws * (
                float(last.get("cache_pinned_gib", 0.0)) + float(last.get("cache_ram_gib", 0.0))
            )

    def close(self) -> None:
        pool, self._pool = self._pool, None
        self._pool_key = None
        self._retained_ram_gib = 0.0
        self._retained_vram_per_rank_gib = 0.0
        if pool is not None:
            pool.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


def run_parallel_sample(
    root: Path,
    swap: Swap,
    parallel_cfg: ParallelConfig,
    text: torch.Tensor,
    width: int,
    height: int,
    seconds: float,
    fps: float,
    steps: int,
    seed: int,
    *,
    first_frame: Optional[torch.Tensor] = None,
    files: Optional[list[Path]] = None,
    session: Optional[ParallelSession] = None,
    dense_overlay: Optional[Path] = None,
    progress: Callable[[int, int], None] = lambda done, total: None,
    interrupt: Callable[[], None] = lambda: None,
    plan_override: Optional[ParallelPlan] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Plan, warn, and execute MAGI-2 sampling across W GPUs (or graceful 1-GPU fallback)."""
    from .sampler import lengths, sample as legacy_sample
    from .memory import plan_clip

    root = Path(root)
    files = inspect_checkpoint(root) if files is None else list(files)
    t, a = lengths(seconds, fps)
    tokens = t * (height // 16) * (width // 16) + a + len(text)
    ckpt_bytes = sum(f.stat().st_size for f in files) + overlay_extra_bytes(dense_overlay)
    ckpt_format = detect_checkpoint_format(files)

    ret_ram, ret_vram = session.retained_memory() if session is not None else (0.0, 0.0)
    plan = plan_override or plan_parallel(
        parallel_cfg,
        swap,
        tokens,
        ckpt_bytes=ckpt_bytes,
        ckpt_format=ckpt_format,
        retain=session is not None,
        retained_ram_gib=ret_ram,
        retained_vram_per_rank_gib=ret_vram,
    )
    notify_user(plan)

    # Multi-GPU path (W in {2, 4, 8})
    if plan.world_size > 1:
        if session is not None:
            if not session._lock.acquire(blocking=False):
                raise RuntimeError("The MAGI-2 multi-GPU session is already in use by another sampler")
            try:
                pool = session.acquire_pool(plan, interrupt=interrupt)
                video, audio, stats = pool.run_sample(
                    root=root,
                    files=files,
                    swap=plan.swap,
                    text=text,
                    width=width,
                    height=height,
                    seconds=seconds,
                    fps=fps,
                    steps=steps,
                    seed=seed,
                    plan=plan,
                    first_frame=first_frame,
                    keep_cache=True,
                    dense_overlay=dense_overlay,
                    progress=progress,
                    interrupt=interrupt,
                )
                session.record_usage(stats)
                return video, audio
            except BaseException:
                session.close()
                raise
            finally:
                session._lock.release()

        pool = ParallelWorkerPool(
            plan.world_size,
            plan.gpu_ids,
            dist_backend=plan.dist_backend,
            env_overrides=plan.nccl_env,
        )
        try:
            pool.start(interrupt=interrupt)
            video, audio, _ = pool.run_sample(
                root=root,
                files=files,
                swap=plan.swap,
                text=text,
                width=width,
                height=height,
                seconds=seconds,
                fps=fps,
                steps=steps,
                seed=seed,
                plan=plan,
                first_frame=first_frame,
                keep_cache=False,
                dense_overlay=dense_overlay,
                progress=progress,
                interrupt=interrupt,
            )
            return video, audio
        finally:
            pool.close()

    # Single-GPU path (W == 1, either requested or auto-fallback)
    device = torch.device(f"cuda:{plan.gpu_ids[0]}") if plan.gpu_ids else torch.device("cpu")
    if plan.use_v2_single_gpu and device.type == "cuda":
        dist_ctx = DistContext(world_size=1, rank=0, local_rank=0, device=device, quant_comm="none")
        video, audio, _, _ = dist_sample_rank(
            root=root,
            swap=plan.swap,
            text=text,
            width=width,
            height=height,
            seconds=seconds,
            fps=fps,
            steps=steps,
            seed=seed,
            dist_ctx=dist_ctx,
            first_frame=first_frame,
            files=files,
            dense_overlay=dense_overlay,
            attn_backend=plan.attn_backend,
            gemm_backend=plan.gemm_backend,
            quant_comm="none",
            vram_budget_gb=plan.vram_cache_gb,
            pinned_ram_gb=plan.pinned_ram_gb,
            ram_budget_gb=plan.ram_cache_gb,
            vram_reserve_gb=plan.vram_reserve_gb,
            moe_only_host=False,
            use_fused_ops=plan.use_fused_ops,
            progress=progress,
            interrupt=interrupt,
            keep_model=False,
        )
        return video, audio

    # Low-VRAM / lossless / CPU / Windows 1-GPU fallback -> proven upstream StreamingTransformer
    single_sess = session.single_gpu_session() if session is not None else None
    safe_swap = plan_clip(swap, tokens, device, single_sess)
    return legacy_sample(
        root, safe_swap, text, width, height, seconds, fps, steps, seed, device,
        first_frame=first_frame, progress=progress, interrupt=interrupt,
        files=files, session=single_sess, dense_overlay=dense_overlay,
    )
