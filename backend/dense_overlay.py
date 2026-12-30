"""Zero-requantization INT8 dense-backbone overlay for 4-bit MAGI-2 checkpoints.

Both 4-bit checkpoints (MAGI-2-W4A8-ConvRot and MAGI-2-NVFP4) quantize all 376
BF16 matrices to 4-bit, leaving the 304 non-routed backbone tensors (18.12B =
3.76% of the 482B model: mm_layers [0,1,38,39], all 40 attention QKV/O_proj,
and all 36 split/merge/shared/modality MLPs) unprotected. Under intense specular
highlights (e.g. LED ring lights reflected in eyes), 4-bit error in those dense
layers can saturate catchlights into glowing white orbs.

This module eliminates the artifact WITHOUT re-quantizing or rewriting any of
the 41 original 4-bit shards:
  1. Reuses a sibling local `MAGI-2-INT8-ConvRot` folder at zero extra disk cost, OR
  2. Streams ONLY the 304 non-routed INT8 tensors (~18.12 GB = 3.7% of the INT8
     repo) from HuggingFace via HTTP Range requests into a single sidecar file
     `<model_dir>/non_routed_int8.safetensors` (< 100 MB peak RAM, atomic save),
  3. Wraps each layer's `safe_open` handle with `OverlayHandle` so the 304
     non-routed dense tensors load in INT8-ConvRot while all 72 routed MoE
     expert banks (96.24% of weights) stream at full speed from the 4-bit shards.

Works transparently on W4A8-ConvRot, NVFP4, and INT4-ConvRot because every
Matrix / ShardedMatrix reads its own `.comfy_quant` and `rotated` flag per tensor.
Importing this module never initializes CUDA or performs network I/O.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import json
import logging
import os
from pathlib import Path
import shutil
import struct
import time
from typing import Callable, Iterable, Optional
import urllib.error
import urllib.request

from safetensors import safe_open

log = logging.getLogger(__name__)

OVERLAY_FILENAME = "non_routed_int8.safetensors"
INT8_HF_REPO = "mesmertech/MAGI-2-INT8-ConvRot"
PROTECT_MODES = ("auto", "download", "off")
_ESTIMATED_OVERLAY_BYTES = 18_120_000_000
_STREAM_CHUNK_BYTES = 4 * 1024 * 1024
_RANGE_GAP_MERGE_BYTES = 2 * 1024 * 1024
_FOURBIT_FORMATS = ("nvfp4", "convrot_w4a4", "asym_w4a8_int8")

_logged_tip_roots: set[str] = set()


def is_non_routed_quant_base(base: str) -> bool:
    """Return True if a quantized tensor base name is a non-routed dense weight (not an MoE bank)."""
    return not (
        base.endswith((".W_gate_up", ".W_down"))
        or base in ("W_gate_up", "W_down")
        or ".W_gate_up." in base
        or ".W_down." in base
    )


def _quant_base_of_key(key: str) -> Optional[str]:
    for suffix in (
        ".comfy_quant",
        ".weight",
        ".weight_hi",
        ".weight_scale",
        ".weight_scale_2",
        ".weight_s_rel",
        ".weight_s_channel",
        ".weight_codebook",
        ".weight_lut5",
        ".weight_lut3",
    ):
        if key.endswith(suffix):
            return key[: -len(suffix)]
    return None


class OverlayHandle:
    """Safe-open-compatible handle overlaying INT8 non-routed tensors onto a 4-bit layer shard."""

    def __init__(self, primary, overlay, layer_prefix: str = "") -> None:
        self._primary = primary
        self._overlay = overlay
        ov_all = set(overlay.keys())
        bases: set[str] = set()
        for k in ov_all:
            if layer_prefix and not k.startswith(layer_prefix):
                continue
            if k.endswith(".comfy_quant"):
                base = k[: -len(".comfy_quant")]
                if is_non_routed_quant_base(base) and f"{base}.weight" in ov_all:
                    bases.add(base)
        self._overridden_bases = bases
        self._overlay_keys: set[str] = set()
        for k in ov_all:
            b = _quant_base_of_key(k)
            if b is not None and b in bases:
                self._overlay_keys.add(k)

        primary_keys = list(primary.keys())
        merged = [k for k in primary_keys if _quant_base_of_key(k) not in bases]
        merged.extend(sorted(self._overlay_keys))
        self._keys = tuple(merged)

    @property
    def num_overridden_tensors(self) -> int:
        return len(self._overridden_bases)

    def keys(self):
        return self._keys

    def get_tensor(self, key: str):
        if key in self._overlay_keys:
            return self._overlay.get_tensor(key)
        return self._primary.get_tensor(key)

    def get_slice(self, key: str):
        if key in self._overlay_keys:
            return self._overlay.get_slice(key)
        return self._primary.get_slice(key)


class DenseOverlay:
    """Manages an open single-file sidecar overlay OR a local sibling INT8-ConvRot directory."""

    def __init__(self, source: Path, layers: int = 40) -> None:
        self.source = Path(source)
        self._file_handle = None
        self._shard_files: Optional[list[Path]] = None
        if self.source.is_file():
            self._file_handle = safe_open(self.source, framework="pt", device="cpu")
        elif self.source.is_dir():
            from .weights import inspect_checkpoint

            self._shard_files = inspect_checkpoint(self.source, layers)
        else:
            raise FileNotFoundError(f"MAGI-2 INT8 dense overlay not found at {self.source}")

    @property
    def is_single_file(self) -> bool:
        return self._file_handle is not None

    @contextmanager
    def wrap_layer(self, primary_handle, layer_idx: int):
        """Yield an OverlayHandle for transformer layer `layer_idx`."""
        prefix = f"block.layers.{layer_idx}."
        if self._file_handle is not None:
            wrapped = OverlayHandle(primary_handle, self._file_handle, prefix)
            yield wrapped if wrapped.num_overridden_tensors else primary_handle
            return
        assert self._shard_files is not None
        idx = layer_idx + 1
        if not (0 <= idx < len(self._shard_files)):
            yield primary_handle
            return
        with safe_open(self._shard_files[idx], framework="pt", device="cpu") as ov:
            wrapped = OverlayHandle(primary_handle, ov, prefix)
            yield wrapped if wrapped.num_overridden_tensors else primary_handle

    def close(self) -> None:
        if self._file_handle is not None:
            # safetensors PySafeSlice / safe_open closes on __exit__ or GC
            exit_fn = getattr(self._file_handle, "__exit__", None)
            if callable(exit_fn):
                try:
                    exit_fn(None, None, None)
                except Exception:
                    pass
            self._file_handle = None


def overlay_identity(overlay_path: Optional[Path]) -> Optional[tuple]:
    """Return a stable cache-invalidation signature for an active dense overlay."""
    if overlay_path is None:
        return None
    p = Path(overlay_path)
    if p.is_file():
        st = p.stat()
        return ("file", str(p.resolve()), st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)
    if p.is_dir():
        idx = p / "model.safetensors.index.json"
        st = idx.stat() if idx.is_file() else p.stat()
        return ("dir", str(p.resolve()), st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)
    return None


def overlay_extra_bytes(overlay_path: Optional[Path]) -> int:
    """Return approximate extra host/VRAM footprint added by an active INT8 dense overlay."""
    if overlay_path is None:
        return 0
    p = Path(overlay_path)
    if p.is_file():
        # Net increase over 4-bit dense weights is roughly half the 18 GB INT8 dense payload
        return max(0, p.stat().st_size // 2)
    if p.is_dir():
        return _ESTIMATED_OVERLAY_BYTES // 2
    return 0


def _validate_overlay_file(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size < 128:
        return False
    try:
        with safe_open(path, framework="pt", device="cpu") as f:
            keys = set(f.keys())
            return any(k.endswith(".comfy_quant") and is_non_routed_quant_base(k[:-12]) for k in keys)
    except Exception:
        return False


def _detect_dir_format(root: Path, files: Optional[list[Path]] = None, layers: int = 40) -> str:
    from .sharded_weights import detect_checkpoint_format
    from .weights import inspect_checkpoint

    shard_files = list(files) if files is not None else inspect_checkpoint(root, layers)
    return detect_checkpoint_format(shard_files)


def _is_complete_int8_dir(folder: Path, layers: int = 40) -> bool:
    if not folder.is_dir():
        return False
    if not (folder / "model.safetensors.index.json").is_file():
        return False
    try:
        return _detect_dir_format(folder, layers=layers) == "int8_tensorwise"
    except Exception:
        return False


def _shards_have_protected_dense(shard_files: list[Path]) -> Optional[bool]:
    """Inspect shard headers to check whether non-routed dense tensors are already INT8 or BF16.

    Returns True if verified already protected, False if any 4-bit non-routed dense tensor is found,
    or None if no layer shards could be inspected.
    """
    candidates = list(shard_files[1:]) if len(shard_files) > 1 else list(shard_files)
    if not candidates:
        return None
    probe = (
        [candidates[i] for i in dict.fromkeys((0, 1, 2, len(candidates) - 1)) if i < len(candidates)]
        if len(candidates) > 4
        else candidates
    )
    saw_dense_quant = False
    saw_bf16_dense = False
    for path in probe:
        try:
            with safe_open(path, framework="pt", device="cpu") as f:
                keys = set(f.keys())
                for k in keys:
                    if not k.endswith(".comfy_quant"):
                        continue
                    base = k[: -len(".comfy_quant")]
                    if not is_non_routed_quant_base(base):
                        continue
                    saw_dense_quant = True
                    cfg = json.loads(bytes(f.get_tensor(k).tolist()))
                    if cfg.get("format") in _FOURBIT_FORMATS:
                        return False
                if not saw_dense_quant:
                    for k in keys:
                        if k.endswith(".weight") and is_non_routed_quant_base(k[:-7]):
                            sl = f.get_slice(k)
                            if sl.get_dtype() == "BF16" and len(sl.get_shape()) == 2:
                                saw_bf16_dense = True
                                break
        except (OSError, ValueError, KeyError):
            continue
    if saw_dense_quant or saw_bf16_dense:
        return True
    return None


def is_dense_protected(
    root: Path,
    *,
    files: Optional[list[Path]] = None,
    layers: int = 40,
    fmt: Optional[str] = None,
) -> bool:
    """Return True if non-routed dense tensors in `root` are already INT8 or BF16 (no overlay needed)."""
    if fmt is None:
        try:
            fmt = _detect_dir_format(root, files=files, layers=layers)
        except Exception:
            fmt = ""
    if fmt in ("int8_tensorwise", "bf16"):
        return True
    shard_files: Optional[list[Path]] = None
    if files is not None:
        shard_files = list(files)
    else:
        try:
            from .weights import inspect_checkpoint

            shard_files = inspect_checkpoint(root, layers)
        except Exception:
            shard_files = None
    if shard_files:
        inspected = _shards_have_protected_dense(shard_files)
        if inspected is not None:
            return inspected
    return fmt in ("swiglu_53_convrot", "lm5_bp_convrot")


def find_existing_overlay(
    root: Path,
    search_roots: Iterable[Path] = (),
    *,
    files: Optional[list[Path]] = None,
    layers: int = 40,
) -> Optional[Path]:
    """Find an already-installed INT8 dense overlay (sidecar file or sibling INT8 folder)."""
    root = Path(root).resolve()
    if is_dense_protected(root, files=files, layers=layers):
        return None

    sidecar = root / OVERLAY_FILENAME
    if _validate_overlay_file(sidecar):
        return sidecar

    # Check sibling MAGI-2-INT8-ConvRot folders at zero extra disk cost!
    dirs_to_scan: list[Path] = [root.parent, *(Path(r) for r in search_roots)]
    seen: set[Path] = set()
    for parent in dirs_to_scan:
        try:
            parent_res = parent.resolve()
        except OSError:
            continue
        if parent_res in seen or not parent_res.is_dir():
            continue
        seen.add(parent_res)
        # Fast path: canonical folder name first
        preferred = parent_res / "MAGI-2-INT8-ConvRot"
        if preferred.is_dir() and preferred.resolve() != root and _is_complete_int8_dir(preferred, layers):
            return preferred.resolve()
        for child in sorted(parent_res.iterdir()):
            if not child.is_dir() or child.name.startswith("."):
                continue
            try:
                cres = child.resolve()
            except OSError:
                continue
            if cres == root or cres == preferred:
                continue
            if "int8" in child.name.lower() and _is_complete_int8_dir(cres, layers):
                return cres
    return None


def _hf_headers(range_spec: Optional[str] = None) -> dict[str, str]:
    headers = {"User-Agent": "ComfyUI-MAGI2Wrapper/dense-overlay"}
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token.strip()}"
    if range_spec:
        headers["Range"] = range_spec
    return headers


def _hf_url(repo: str, filename: str, revision: str = "main") -> str:
    endpoint = (os.environ.get("HF_ENDPOINT") or "https://huggingface.co").rstrip("/")
    return f"{endpoint}/{repo}/resolve/{revision}/{filename}"


def _http_get_bytes(url: str, *, range_spec: Optional[str] = None, timeout: float = 30.0, retries: int = 4) -> bytes:
    last_err: Optional[Exception] = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=_hf_headers(range_spec))
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                if range_spec is not None and resp.status != 206:
                    raise RuntimeError(f"Expected HTTP 206 Partial Content for {url} ({range_spec}), got {resp.status}")
                return resp.read()
        except Exception as exc:
            last_err = exc
            if attempt + 1 < retries:
                time.sleep(min(8.0, 1.5 * (2**attempt)))
    raise RuntimeError(f"Failed fetching {url} ({range_spec or 'full'}): {last_err}") from last_err


def _fetch_remote_safetensors_header(repo: str, shard: str, revision: str = "main") -> tuple[int, dict]:
    url = _hf_url(repo, shard, revision)
    raw_len = _http_get_bytes(url, range_spec="bytes=0-7")
    header_len = struct.unpack("<Q", raw_len)[0]
    if header_len == 0 or header_len > 64 * 1024 * 1024:
        raise ValueError(f"Invalid safetensors header length {header_len} in {shard}")
    raw_hdr = _http_get_bytes(url, range_spec=f"bytes=8-{8 + header_len - 1}")
    return 8 + header_len, json.loads(raw_hdr.decode("utf-8"))


def plan_remote_int8_dense_overlay(
    repo: str = INT8_HF_REPO,
    revision: str = "main",
    *,
    max_workers: int = 6,
) -> tuple[list[tuple[str, int, list[tuple[str, dict, int, int]]]], int]:
    """Inspect remote INT8-ConvRot safetensors headers via HTTP Range to plan exact byte transfers.

    Returns (shard_plans, total_payload_bytes) where each shard plan is:
      (shard_filename, data_base_offset, [(tensor_key, meta_dict, abs_start, abs_end), ...])
    sorted by abs_start within each shard for sequential range coalescing.
    """
    idx_bytes = _http_get_bytes(_hf_url(repo, "model.safetensors.index.json", revision))
    weight_map: dict[str, str] = json.loads(idx_bytes.decode("utf-8"))["weight_map"]

    by_shard: dict[str, list[str]] = {}
    for k, shard in weight_map.items():
        if not k.endswith(".comfy_quant"):
            continue
        base = k[: -len(".comfy_quant")]
        if not is_non_routed_quant_base(base):
            continue
        for suffix in (".comfy_quant", ".weight", ".weight_scale"):
            full_k = base + suffix
            if full_k in weight_map:
                by_shard.setdefault(weight_map[full_k], []).append(full_k)

    shards_sorted = sorted(by_shard)
    headers_by_shard: dict[str, tuple[int, dict]] = {}
    with ThreadPoolExecutor(max_workers=min(max_workers, max(1, len(shards_sorted)))) as pool:
        futs = {
            pool.submit(_fetch_remote_safetensors_header, repo, sh, revision): sh
            for sh in shards_sorted
        }
        for fut, sh in futs.items():
            headers_by_shard[sh] = fut.result()

    plans: list[tuple[str, int, list[tuple[str, dict, int, int]]]] = []
    total_bytes = 0
    for sh in shards_sorted:
        data_base, hdr = headers_by_shard[sh]
        entries: list[tuple[str, dict, int, int]] = []
        for k in by_shard[sh]:
            meta = hdr.get(k)
            if not isinstance(meta, dict) or "data_offsets" not in meta:
                raise ValueError(f"Key {k} missing from remote header of {sh}")
            rel_a, rel_b = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
            entries.append((k, meta, data_base + rel_a, data_base + rel_b))
            total_bytes += rel_b - rel_a
        entries.sort(key=lambda item: item[2])
        plans.append((sh, data_base, entries))
    return plans, total_bytes


def _coalesce_ranges(
    entries: list[tuple[str, dict, int, int]],
    gap_limit: int = _RANGE_GAP_MERGE_BYTES,
) -> list[tuple[int, int, list[tuple[str, int, int]]]]:
    """Merge nearby tensor byte spans into contiguous HTTP Range windows."""
    if not entries:
        return []
    groups: list[tuple[int, int, list[tuple[str, int, int]]]] = []
    cur_start = entries[0][2]
    cur_end = entries[0][3]
    cur_items = [(entries[0][0], entries[0][2], entries[0][3])]
    for k, _, a, b in entries[1:]:
        if a - cur_end <= gap_limit:
            cur_end = max(cur_end, b)
            cur_items.append((k, a, b))
        else:
            groups.append((cur_start, cur_end, cur_items))
            cur_start, cur_end = a, b
            cur_items = [(k, a, b)]
    groups.append((cur_start, cur_end, cur_items))
    return groups


def download_int8_dense_overlay(
    dest_file: Path,
    *,
    repo: str = INT8_HF_REPO,
    revision: str = "main",
    progress: Optional[Callable[[int, int], None]] = None,
    interrupt: Callable[[], None] = lambda: None,
) -> Path:
    """Stream ONLY the 304 non-routed INT8 tensors (~18.12 GB) into one safetensors sidecar file.

    Uses HTTP Range reads and streams straight to disk in 4 MiB chunks (< 64 MiB RAM),
    checking `interrupt()` cleanly and atomically swapping `.tmp` -> final file on success.
    """
    dest_file = Path(dest_file).resolve()
    if _validate_overlay_file(dest_file):
        return dest_file

    log.info("Planning INT8 dense overlay download from %s (HTTP Range header probe)...", repo)
    plans, total_bytes = plan_remote_int8_dense_overlay(repo, revision)

    # Check free disk space up front
    dest_file.parent.mkdir(parents=True, exist_ok=True)
    free_bytes = shutil.disk_usage(dest_file.parent).free
    if total_bytes + 512 * 1024 * 1024 > free_bytes:
        raise OSError(
            f"Not enough free disk space for INT8 dense overlay: needs {total_bytes / 1e9:.2f} GB, "
            f"available {free_bytes / 1e9:.2f} GB under {dest_file.parent}"
        )

    # Build output safetensors header upfront with deterministic offsets
    out_header: dict[str, object] = {
        "__metadata__": {
            "source_repo": repo,
            "revision": revision,
            "kind": "magi2_non_routed_int8_overlay",
        }
    }
    cursor = 0
    for _, _, entries in plans:
        for k, meta, a, b in entries:
            length = b - a
            out_header[k] = {
                "dtype": meta["dtype"],
                "shape": meta["shape"],
                "data_offsets": [cursor, cursor + length],
            }
            cursor += length
    assert cursor == total_bytes

    hdr_bytes = json.dumps(out_header, separators=(",", ":")).encode("utf-8")
    pad = (-len(hdr_bytes)) % 8
    if pad:
        hdr_bytes += b" " * pad

    tmp_path = dest_file.with_suffix(".safetensors.tmp")
    written_payload = 0
    log.info(
        "Streaming %.2f GB INT8 dense overlay (%d shards) to %s...",
        total_bytes / 1e9,
        len(plans),
        dest_file,
    )
    try:
        with open(tmp_path, "wb") as out_f:
            out_f.write(struct.pack("<Q", len(hdr_bytes)))
            out_f.write(hdr_bytes)

            for sh, _, entries in plans:
                interrupt()
                url = _hf_url(repo, sh, revision)
                for r_start, r_end, items in _coalesce_ranges(entries):
                    # Stream this contiguous HTTP range and extract exact tensor slices in order!
                    last_err: Optional[Exception] = None
                    for attempt in range(4):
                        interrupt()
                        req = urllib.request.Request(
                            url, headers=_hf_headers(f"bytes={r_start}-{r_end - 1}")
                        )
                        try:
                            with urllib.request.urlopen(req, timeout=60.0) as resp:
                                if resp.status != 206:
                                    raise RuntimeError(f"Expected 206 for {sh}, got {resp.status}")
                                pos = r_start
                                item_idx = 0
                                start_written = written_payload
                                seek_back = out_f.tell()
                                while item_idx < len(items):
                                    interrupt()
                                    chunk = resp.read(_STREAM_CHUNK_BYTES)
                                    if not chunk:
                                        raise EOFError(f"Truncated range stream on {sh} at offset {pos}")
                                    c_start = pos
                                    c_end = pos + len(chunk)
                                    pos = c_end
                                    while item_idx < len(items):
                                        _, t_a, t_b = items[item_idx]
                                        if t_a >= c_end:
                                            break
                                        ov_a = max(c_start, t_a)
                                        ov_b = min(c_end, t_b)
                                        if ov_b > ov_a:
                                            out_f.write(chunk[ov_a - c_start : ov_b - c_start])
                                            written_payload += ov_b - ov_a
                                        if t_b <= c_end:
                                            item_idx += 1
                                        else:
                                            break
                                    if progress is not None:
                                        progress(written_payload, total_bytes)
                                last_err = None
                                break
                        except Exception as exc:
                            last_err = exc
                            # Rewind output file to the start of this range before retrying
                            out_f.seek(seek_back)
                            out_f.truncate(seek_back)
                            written_payload = start_written
                            if attempt + 1 < 4:
                                time.sleep(min(8.0, 1.5 * (2**attempt)))
                    if last_err is not None:
                        raise RuntimeError(
                            f"Failed downloading INT8 dense range from {sh}: {last_err}"
                        ) from last_err

            if written_payload != total_bytes:
                raise RuntimeError(
                    f"INT8 dense overlay size mismatch: wrote {written_payload}, expected {total_bytes}"
                )
            out_f.flush()
            os.fsync(out_f.fileno())

        os.replace(tmp_path, dest_file)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise

    if not _validate_overlay_file(dest_file):
        dest_file.unlink(missing_ok=True)
        raise RuntimeError(f"Downloaded INT8 dense overlay failed validation: {dest_file}")
    log.info("INT8 dense overlay ready: %s (%.2f GB)", dest_file, dest_file.stat().st_size / 1e9)
    return dest_file


def resolve_dense_overlay(
    root: Path,
    mode: str = "auto",
    *,
    files: Optional[list[Path]] = None,
    search_roots: Iterable[Path] = (),
    progress: Optional[Callable[[int, int], None]] = None,
    interrupt: Callable[[], None] = lambda: None,
) -> Optional[Path]:
    """Resolve the active INT8 dense overlay for `root` according to user `mode` ('auto'|'download'|'off')."""
    if mode not in PROTECT_MODES:
        raise ValueError(f"protect_dense_int8 must be one of {PROTECT_MODES}, got {mode!r}")
    if mode == "off":
        return None

    root = Path(root).resolve()
    try:
        fmt = _detect_dir_format(root, files=files)
    except Exception:
        fmt = ""
    if is_dense_protected(root, files=files, fmt=fmt):
        return None

    existing = find_existing_overlay(root, search_roots, files=files)
    if existing is not None:
        log.info(
            "MAGI-2 INT8 dense protection active for %s using %s (304 non-routed tensors protected)",
            root.name,
            existing,
        )
        return existing

    if mode == "download":
        return download_int8_dense_overlay(
            root / OVERLAY_FILENAME,
            progress=progress,
            interrupt=interrupt,
        )

    # mode == "auto" without local overlay: stay offline-friendly and log one clear tip
    key = str(root)
    if key not in _logged_tip_roots:
        _logged_tip_roots.add(key)
        log.info(
            "MAGI-2 running 4-bit checkpoint (%s) without INT8 dense overlay. "
            "Set protect_dense_int8='download' on MAGI-2 Load Model (or run "
            "'python download.py --upgrade-dense-int8 \"%s\"') to stream the 18 GB INT8 dense "
            "backbone overlay and prevent 4-bit eye/specular artifacts without re-quantizing.",
            fmt or root.name,
            root,
        )
    return None
