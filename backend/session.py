"""Optional reuse of packed weights between prompts sharing one ComfyUI loader."""
from contextlib import contextmanager
from pathlib import Path
from threading import Lock

from .dense_overlay import overlay_identity
from .stream import StreamingTransformer
from .weights import _GIB, _canonical_device, _cuda_headroom, _host_headroom


def _identity(path):
    path = Path(path)
    st = path.stat()
    return path, st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def _release_cache(cache):
    # A cancellation traceback can still reference the model. Release only
    # our cache, leaving PyTorch's allocator available to other ComfyUI nodes.
    cache.tensors.clear()
    cache.ram_used = cache.vram_used = 0


class WeightSession:
    """Owned by the loader output. Never retain prompts, latents or callbacks."""

    def __init__(self):
        self._lock = Lock()
        self._key = None
        self._packed = None

    def retained_gib(self, device):
        packed, key = self._packed, self._key
        if packed is None or key is None or key[1] != _canonical_device(device):
            return 0, 0
        return packed[0].used_gib()

    def retained_budget(self, device):
        packed, key = self._packed, self._key
        if packed is None or key is None or key[1] != _canonical_device(device):
            return None
        return key[0]

    @contextmanager
    def open(self, root, swap, device, on_layer, interrupt, cfg, *, files, dense_overlay=None):
        # A session has a single owner at a time, including on cancellation.
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("The MAGI-2 loader cache is in use by another sampler")
        packed = None
        try:
            target = _canonical_device(device)
            packed, self._packed = self._packed, None
            prev_key, self._key = self._key, None
            key = (
                (swap.ram_cache_gb, swap.vram_cache_gb),
                target,
                _identity(Path(root) / "model.safetensors.index.json"),
                tuple(map(_identity, files)),
                overlay_identity(dense_overlay),
            )
            if packed is not None and (
                    key != prev_key or (packed[0].ram_used and not _host_headroom())
                    or (packed[0].vram_used and _cuda_headroom(target) < 8 * _GIB)):
                _release_cache(packed[0])
                packed = None
            model = StreamingTransformer(
                root, swap, target, on_layer, interrupt, cfg, files=files, dense_overlay=dense_overlay
            )
            completed = False
            try:
                if packed is not None:
                    model.cache, model._disk_plan = packed
                    packed = None
                yield model
                completed = True
            finally:
                model.close()
                if not completed and model.cache is not None:
                    _release_cache(model.cache)
            # This point is reached only after successful sampling and cleanup.
            if (model.cache and model.cache.frozen and model.cache.tensors
                    and model._disk_plan is not None):
                self._key = key
                self._packed = (model.cache, model._disk_plan)
            elif model.cache is not None:
                _release_cache(model.cache)
        except BaseException:
            if packed is not None:
                _release_cache(packed[0])
            raise
        finally:
            self._lock.release()
