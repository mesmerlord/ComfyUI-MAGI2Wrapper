"""ComfyUI bindings. Importing the extension never opens checkpoints or initializes CUDA."""
from __future__ import annotations

from pathlib import Path


_DEFAULTS = {
    "model": "MAGI-2-SN-QTIP-LDLQ-258",
    "text_encoder": "text_encoder",
    "video_decoder": "turbo_vae",
    "audio_decoder": "ear_vae.pyt",
    "vae": "Wan2.2_VAE.pth",
}


def _roots():
    import folder_paths

    try:
        extra = folder_paths.get_folder_paths("magi2")
    except KeyError:
        extra = ()
    return list(dict.fromkeys([*(Path(p) for p in extra), Path(folder_paths.models_dir) / "magi2"]))


def _text_roots():
    import folder_paths

    roots = _roots()
    for category in ("text_encoders", "clip"):
        try:
            roots.extend(Path(p) for p in folder_paths.get_folder_paths(category))
        except KeyError:
            pass
    roots.append(Path(folder_paths.models_dir) / "text_encoders")
    return list(dict.fromkeys(roots))


def _models(kind):
    """Match only children of configured roots, including user-installed symlinks."""
    if kind == "text_encoder":
        from .backend.encoders import discover
        return discover(_text_roots())
    result = {}
    for root in _roots():
        if not root.is_dir():
            continue
        for child in root.iterdir():
            if child.name.startswith("."):
                continue
            if kind == "model":
                ok = (child / "model.safetensors.index.json").is_file() and (
                    (child / "audio_latent_stats.safetensors").is_file() or child.name.lower().startswith("magi")
                )
            elif kind == "video_decoder":
                ok = (child / "config.json").is_file() and (child / "model.safetensors").is_file()
            elif kind == "audio_decoder":
                ok = (child.is_file() and child.suffix.lower() == ".pyt") or (
                    child / "pretrained_weight" / "ear_vae_44k.pyt"
                ).is_file()
            elif kind == "vae":
                ok = child.is_file() and child.suffix.lower() == ".pth"
            else:
                raise KeyError(kind)
            if ok:
                result.setdefault(child.name, child)
    return result


def _choices(kind, tooltip=None):
    preferred = _DEFAULTS[kind]
    options = sorted(_models(kind), key=lambda s: (s != preferred, s.casefold()))
    if kind == "text_encoder":
        # Old workflows used the literal folder name even on single-quant installs.
        choices = list(dict.fromkeys(["auto", *options, preferred]))
    else:
        # Keep examples openable even before the first download.
        choices = options or [preferred]
    return (choices, {"tooltip": tooltip}) if tooltip else (choices,)


def _missing_hint(kind):
    if kind == "model":
        return "Run `python download.py --format ldlq258 --text-encoder q4_k_m` (or pick another --format)"
    if kind == "text_encoder":
        return "Select 'auto' or run `python download.py --text-only --text-encoder q4_k_m`"
    if kind == "vae":
        return "Run `python download.py --components-only --i2v` (or `--r2v-only`)"
    return "Run `python download.py --components-only`"


def _path(kind, name):
    # Never join a submitted workflow string to a filesystem path.
    options = _models(kind)
    if kind == "text_encoder" and (name == "auto" or (name == "text_encoder" and name not in options)):
        from .backend.encoders import check_files
        if not options:
            raise FileNotFoundError("Install Qwen3.5-27B in models/magi2 or models/text_encoders. "
                                    "For a smaller model run `python download.py --text-only --text-encoder q4_k_m`.")
        for candidate in sorted(options, key=lambda k: (k != "text_encoder", k.casefold())):
            try:
                check_files(options[candidate])
            except (OSError, ValueError, KeyError):
                continue
            return options[candidate]
        check_files(next(iter(options.values())))
    if name not in options:
        roots = _text_roots() if kind == "text_encoder" else _roots()
        raise FileNotFoundError(
            f"MAGI-2 {kind} {name!r} was not found under "
            f"{', '.join(map(str, roots))}. {_missing_hint(kind)} and refresh the model list."
        )
    return options[name]


def _check_paths(**names):
    try:
        for kind, name in names.items():
            if name is None:
                continue
            path = _path(kind, name)
            if kind == "model":
                from .backend.weights import inspect_checkpoint
                if not (path / "audio_latent_stats.safetensors").is_file():
                    return f"Missing audio_latent_stats.safetensors in {path}"
                inspect_checkpoint(path)
            if kind == "text_encoder":
                from .backend.encoders import check_files
                check_files(path)
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        return str(error)
    return True


def _check_dimensions(width, height):
    for name, value in (("width", width), ("height", height)):
        if value is not None and (not isinstance(value, int) or value % 16 or not 64 <= value <= 2048):
            return f"MAGI-2 {name} must be a multiple of 16 from 64 to 2048. Got {value}."
    return True


def _prepare(gib):
    from comfy import model_management as mm

    mm.throw_exception_if_processing_interrupted()
    device = mm.get_torch_device()
    if getattr(device, "type", None) == "cuda":
        import torch
        if not torch.version.hip and torch.cuda.get_device_capability(device)[0] < 8:
            raise RuntimeError("MAGI-2 requires BF16 support. Use an NVIDIA Ampere or newer GPU.")
    mm.free_memory(gib * 1024**3, device)
    return device, mm.throw_exception_if_processing_interrupted


def _dimensions():
    return {
        "width": ("INT", {"default": 640, "min": 64, "max": 2048, "step": 16}),
        "height": ("INT", {"default": 352, "min": 64, "max": 2048, "step": 16}),
    }


class MAGI2BlockSwap:
    CATEGORY = "MAGI-2/loading"
    RETURN_TYPES = ("MAGI2_SWAP",)
    RETURN_NAMES = ("swap",)
    FUNCTION = "settings"
    DESCRIPTION = "Automatically fit layer-striped weight caches and expert batches to available RAM and VRAM. Set smaller limits to leave room for other apps."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "experts_per_batch": ("INT", {"default": 0, "min": 0, "max": 128,
                "tooltip": "Zero selects the batch size automatically. A positive value caps the number of experts loaded together."}),
            "token_chunk": ("INT", {"default": 0, "min": 0, "max": 16384, "step": 32,
                "tooltip": "Zero selects a chunk size automatically. A positive value caps rows processed together."}),
            "prefetch": ("BOOLEAN", {"default": True,
                "tooltip": "Overlap next-batch O_DIRECT/RAM reads and Head-0 prefetch into reusable pinned staging buffers during GPU work. Disable only to minimize RAM."}),
            "fast_grouped_mm": ("BOOLEAN", {"default": True,
                "tooltip": "Use fused Triton & INT8 Tensor Core expert kernels (SN-QTIP-L12, SwiGLU-535, W4A8, INT8) when supported. Disable to force the PyTorch BF16 fallback."}),
        }, "optional": {
            "ram_cache_gb": ("INT", {"default": -1, "min": -1, "max": 512, "step": 1,
                "tooltip": "−1 selects a safe RAM cache budget automatically (layer-striped across Pinned + Pageable RAM). 0 disables host weight caching. Positive values cap cached weights in GiB."}),
            "vram_cache_gb": ("INT", {"default": -1, "min": -1, "max": 256, "step": 1,
                "tooltip": "−1 selects a safe VRAM cache budget automatically (layer-striped per-head; automatically 0 on ≤12 GB GPUs or long 720p clips). 0 disables VRAM caching. Positive values cap VRAM cache in GiB."}),
        }}

    def settings(self, experts_per_batch, token_chunk, prefetch, fast_grouped_mm, ram_cache_gb=0, vram_cache_gb=0):
        from .backend.memory import requested_limits

        return (requested_limits(experts_per_batch, token_chunk, prefetch, fast_grouped_mm,
                                 ram_cache_gb, vram_cache_gb),)


class MAGI2ModelLoader:
    CATEGORY = "MAGI-2/loading"
    RETURN_TYPES = ("MAGI2_MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "load"
    DESCRIPTION = "Validate and register a MAGI-2 transformer folder (SN-QTIP-LDLQ-258, SN-QTIP-282, SwiGLU-535, NVFP4, INT4, W4A8, INT8, BF16). Weight shards stream on demand in the sampler."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": _choices("model", "Installed MAGI-2 transformer folder under models/magi2. Recommended for consumer GPUs: MAGI-2-SN-QTIP-LDLQ-258 (144.8 GiB)."),
        }, "optional": {
            "swap": ("MAGI2_SWAP", {
                "tooltip": "Optional memory and streaming limits from MAGI-2 Block Swap. Leave disconnected for automatic per-clip limits.",
            }),
            "keep_cache": ("BOOLEAN", {"default": False,
                "tooltip": "Retain the selected RAM and VRAM caches between clips. Only for dedicated machines with spare memory. Clear ComfyUI’s node cache to release them."}),
        }}

    @classmethod
    def VALIDATE_INPUTS(cls, model=None):
        return _check_paths(model=model)

    def load(self, model, swap=None, keep_cache=False):
        from .backend.weights import inspect_checkpoint
        from .backend.memory import requested_limits

        root = _path("model", model)
        if not (root / "audio_latent_stats.safetensors").is_file():
            raise FileNotFoundError(f"Missing audio_latent_stats.safetensors in {root}")
        swap = swap or requested_limits()
        loaded = (root, swap, inspect_checkpoint(root))
        if keep_cache and (swap.ram_cache_gb or swap.vram_cache_gb):
            from .backend.session import WeightSession
            loaded += (WeightSession(),)
        return (loaded,)


class MAGI2TextEncode:
    CATEGORY = "MAGI-2/conditioning"
    RETURN_TYPES = ("MAGI2_TEXT",)
    RETURN_NAMES = ("text",)
    FUNCTION = "encode"
    DESCRIPTION = "Auto finds installed Qwen3.5-27B encoders. Select a folder or GGUF file to override it. Connect optional R2V references to condition Qwen on ref_1, ref_2, ..."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "text_encoder": _choices("text_encoder"),
            "prompt": ("STRING", {"multiline": True, "default": ""}),
        }, "optional": {
            "references": ("MAGI2_REFERENCES", {
                "tooltip": "Optional ordered R2V references (ref_1, ref_2, ...). Also accepts @ImageN/@VideoN/@AudioN/@RefN aliases.",
            }),
        }}

    @classmethod
    def VALIDATE_INPUTS(cls, text_encoder=None):
        return _check_paths(text_encoder=text_encoder)

    def encode(self, text_encoder, prompt, references=None):
        from comfy.utils import ProgressBar
        from .backend.text import encode_text, FEATURE_LAYER

        path = _path("text_encoder", text_encoder)
        reserve = 5 if (references is not None and getattr(references, "has_visual", False)) else 3
        device, interrupt = _prepare(reserve)
        bar = ProgressBar(FEATURE_LAYER + 1)
        return (encode_text(path, prompt, device, interrupt=interrupt, progress=bar.update_absolute,
                            roots=_text_roots(), references=references),)


class MAGI2ReferenceImage:
    CATEGORY = "MAGI-2/conditioning"
    RETURN_TYPES = ("MAGI2_REFERENCES",)
    RETURN_NAMES = ("references",)
    FUNCTION = "add"
    DESCRIPTION = "Add one or more reference images in slot order (ref_1, ref_2, ...). Each image in a batch becomes an independent reference slot. Chain via references."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE", {
                "tooltip": "One or more reference images. Each image in a batch becomes an independent ordered reference slot.",
            }),
        }, "optional": {
            "references": ("MAGI2_REFERENCES", {"tooltip": "Optional previous reference chain to append after."}),
            "image_2": ("IMAGE", {"tooltip": "Optional additional reference image or batch appended after image."}),
            "image_3": ("IMAGE", {"tooltip": "Optional additional reference image or batch appended after image_2."}),
            "image_4": ("IMAGE", {"tooltip": "Optional additional reference image or batch appended after image_3."}),
        }}

    def add(self, image, references=None, image_2=None, image_3=None, image_4=None):
        from .backend.references import append_image_references

        return (append_image_references(image, image_2, image_3, image_4, previous=references),)


class MAGI2ReferenceVideo:
    CATEGORY = "MAGI-2/conditioning"
    RETURN_TYPES = ("MAGI2_REFERENCES",)
    RETURN_NAMES = ("references",)
    FUNCTION = "add"
    DESCRIPTION = "Add a reference video (2-30 s) from a ComfyUI VIDEO or IMAGE frames + fps, optionally paired with audio. Chain via references."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "fps": ("FLOAT", {
                "default": 12.5, "min": 1.0, "max": 120.0, "step": 0.5,
                "tooltip": "Frame rate of connected frames. Ignored when a ComfyUI VIDEO input supplies its own frame rate.",
            }),
            "include_video_audio": ("BOOLEAN", {
                "default": True,
                "tooltip": "Use the VIDEO input's embedded audio track when no separate audio input is connected.",
            }),
        }, "optional": {
            "references": ("MAGI2_REFERENCES", {"tooltip": "Optional previous reference chain to append after."}),
            "video": ("VIDEO", {"tooltip": "Optional ComfyUI VIDEO input (e.g. Load Video), 2-30 s."}),
            "frames": ("IMAGE", {"tooltip": "Optional image-frame sequence [T, H, W, 3] at fps, 2-30 s. Use instead of video."}),
            "audio": ("AUDIO", {"tooltip": "Optional paired audio track for this video. Overrides embedded video audio."}),
        }}

    @classmethod
    def VALIDATE_INPUTS(cls, fps=None):
        import math
        if fps is not None and (isinstance(fps, bool) or not isinstance(fps, (int, float))
                                or not math.isfinite(fps) or fps <= 0):
            return "Reference video fps must be positive and finite."
        return True

    def add(self, fps, include_video_audio, references=None, video=None, frames=None, audio=None):
        from .backend.references import append_video_reference

        return (append_video_reference(
            video=video, frames=frames, fps=float(fps), audio=audio,
            include_video_audio=bool(include_video_audio), previous=references,
        ),)


class MAGI2ReferenceAudio:
    CATEGORY = "MAGI-2/conditioning"
    RETURN_TYPES = ("MAGI2_REFERENCES",)
    RETURN_NAMES = ("references",)
    FUNCTION = "add"
    DESCRIPTION = "Add a standalone reference audio clip (2-30 s) in slot order. Chain via references."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "audio": ("AUDIO", {"tooltip": "Standalone reference audio track (2-30 s)."}),
        }, "optional": {
            "references": ("MAGI2_REFERENCES", {"tooltip": "Optional previous reference chain to append after."}),
        }}

    def add(self, audio, references=None):
        from .backend.references import append_audio_reference

        return (append_audio_reference(audio, previous=references),)


class MAGI2EncodeReferences:
    CATEGORY = "MAGI-2/conditioning"
    RETURN_TYPES = ("MAGI2_REF_LATENTS",)
    RETURN_NAMES = ("ref_latents",)
    FUNCTION = "encode"
    DESCRIPTION = "Encode R2V references with Wan 2.2 VAE (images/videos) and EAR-VAE (audio) for the MAGI-2 Sampler."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "references": ("MAGI2_REFERENCES",),
            "vae": _choices("vae"),
            "audio_decoder": _choices("audio_decoder"),
        }}

    def encode(self, references, vae, audio_decoder):
        from comfy.utils import ProgressBar
        from .backend.media import encode_references
        from .backend.references import ReferenceBundle, split_groups

        if not isinstance(references, ReferenceBundle):
            raise TypeError(f"Expected MAGI2_REFERENCES bundle, got {type(references).__name__}")
        vae_path = _path("vae", vae) if references.has_visual else None
        audio_path = _path("audio_decoder", audio_decoder) if references.has_audio else None
        images, videos, audios, _ = split_groups(references.groups)
        total = max(1, len(images) + len(videos) + len(audios))
        device, interrupt = _prepare(4)
        bar = ProgressBar(total)
        latents = encode_references(
            references, vae_path, audio_path, device, interrupt=interrupt, progress=bar.update_absolute,
        )
        interrupt()
        return (latents,)


class MAGI2EncodeFrame:
    CATEGORY = "MAGI-2/conditioning"
    RETURN_TYPES = ("MAGI2_FRAME",)
    RETURN_NAMES = ("first_frame",)
    FUNCTION = "encode"
    DESCRIPTION = "Center-crop and encode the first image with the Wan 2.2 VAE. Match the sampler's width and height."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"image": ("IMAGE",), "vae": _choices("vae"), **_dimensions()}}

    @classmethod
    def VALIDATE_INPUTS(cls, vae=None, width=None, height=None):
        dims = _check_dimensions(width, height)
        return _check_paths(vae=vae) if dims is True else dims

    def encode(self, image, vae, width, height):
        from .backend.media import encode_frame

        path = _path("vae", vae)
        device, interrupt = _prepare(4)
        frame = encode_frame(path, image, width, height, device)
        interrupt()
        return (frame,)


class MAGI2SolAttention:
    CATEGORY = "MAGI-2/attention"
    RETURN_TYPES = ("MAGI2_SOL_ATTENTION",)
    RETURN_NAMES = ("sol_attention",)
    FUNCTION = "settings"
    DESCRIPTION = ("Block-sparse Sol-Attn settings for MAGI-2. Connect to MAGI-2 Sampler or "
                   "MAGI-2 Batch Sampler to enable it for that run; leave the optional input "
                   "disconnected to keep the existing dense attention path. Uses the Sol-Attn "
                   "kernel bundled with current ComfyUI (comfy_kitchen), so no extra install is needed.")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "tau": ("FLOAT", {"default": 1.3, "min": 0.0, "max": 4.0, "step": 0.05,
                "tooltip": "Sol-Attn routing threshold in sigmas. Higher is sparser: about 1.0 keeps ~16% of key blocks exact, 1.5 ~7%, 2.0 ~2.7%. Start at 1.3."}),
            "extra_tokens": ("INT", {"default": 256, "min": 0, "max": 256, "step": 64,
                "tooltip": "Extra top-scoring tokens each query block attends beyond its routed blocks (0-256, multiple of 64). 256 is the recommended H3-style default; 0 is fastest and least exact."}),
            "min_tokens": ("INT", {"default": 12288, "min": 0, "max": 1 << 20, "step": 512,
                "tooltip": "Sequences shorter than this stay on the existing dense attention path. Below roughly 12k tokens dense attention is usually faster."}),
            "keep_audio_text": ("BOOLEAN", {"default": True,
                "tooltip": "Keep the generated audio and text suffix exact (recommended; H3-style guard). Automatically skipped for runs with R2V reference tokens because MAGI-2 shares their modality layout."}),
        }}

    def settings(self, tau, extra_tokens, min_tokens, keep_audio_text=True):
        from .backend.attention import SolAttentionConfig

        tau = float(tau)
        if not 0.0 <= tau <= 4.0:
            raise ValueError("Sol-Attn tau must be between 0 and 4.")
        extra_tokens = int(extra_tokens)
        if extra_tokens < 0 or extra_tokens > 256 or extra_tokens % 64:
            raise ValueError("Sol-Attn extra_tokens must be 0, 64, 128, 192 or 256.")
        min_tokens = int(min_tokens)
        if min_tokens < 0:
            raise ValueError("Sol-Attn min_tokens must be non-negative.")
        return (SolAttentionConfig(
            tau=tau,
            extra_tokens=extra_tokens,
            min_tokens=min_tokens,
            keep_audio_text=bool(keep_audio_text),
        ),)


class MAGI2Sampler:
    CATEGORY = "MAGI-2"
    RETURN_TYPES = ("MAGI2_SAMPLES",)
    RETURN_NAMES = ("samples",)
    FUNCTION = "run"
    DESCRIPTION = "Generate video and stereo audio latents together. Attention automatically selects SageAttention 3/2 when installed, else PyTorch cuDNN/Flash/Tiled (override with MAGI2_ATTN_BACKEND). Enable ck_attention to force Comfy Kitchen INT8 dense attention (CK), or connect MAGI-2 Sol Attention for block-sparse attention. Disconnected Sol keeps the existing dense path. Optional first frame and R2V references condition the clip."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MAGI2_MODEL",),
            "text": ("MAGI2_TEXT",),
            **_dimensions(),
            "seconds": ("FLOAT", {"default": 5.0, "min": 0.1, "max": 30.0, "step": 0.1,
                "tooltip": "Clip length rounds up to the nearest supported frame count."}),
            "fps": ("FLOAT", {"default": 12.5, "min": 12.5, "max": 25.0, "step": 12.5, "round": 0.1,
                "tooltip": "12.5 fps (faster, default templates) or 25.0 fps (smoother motion; ~2x tokens)."}),
            "steps": ("INT", {"default": 16, "min": 1, "max": 100,
                "tooltip": "Euler denoising steps (16 is the standard MAGI-2 setting)."}),
            "seed": ("INT", {"default": 42, "min": 0, "max": 0xffffffffffffffff, "control_after_generate": True}),
        }, "optional": {
            "first_frame": ("MAGI2_FRAME",),
            "ref_latents": ("MAGI2_REF_LATENTS", {
                "tooltip": "Optional encoded R2V references from MAGI-2 Encode References.",
            }),
            "sol_attention": ("MAGI2_SOL_ATTENTION", {
                "tooltip": "Optional MAGI-2 Sol Attention settings. Connect to enable block-sparse Sol attention for this run; disconnected keeps it off.",
            }),
            "ck_attention": ("BOOLEAN", {"default": False,
                "tooltip": "Use Comfy Kitchen INT8 dense attention (CK) for this run, with MAGI-2's learned sink preserved exactly. Requires comfy-kitchen CUDA INT8 kernels; falls back if unavailable. Off keeps the existing auto/Sage/PyTorch selection."}),
        }}

    @classmethod
    def VALIDATE_INPUTS(cls, width=None, height=None, fps=None):
        if fps is not None and fps not in (12.5, 25.0):
            return "Choose 12.5 or 25 fps."
        return _check_dimensions(width, height)

    def run(self, model, text, width, height, seconds, fps, steps, seed, first_frame=None, ref_latents=None,
            sol_attention=None, ck_attention=False):
        from comfy.utils import ProgressBar
        from .backend.references import reference_token_count, validate_reference_latents
        from .backend.sampler import lengths, sample
        from .backend.memory import activation_reserve, plan_clip
        from .backend.attention import attention_backend_override, normalize_sol_config, sol_attention_override

        root, swap, files = model[:3]
        session = model[3] if len(model) > 3 else None
        if fps not in (12.5, 25.0):
            raise ValueError("Choose 12.5 or 25 fps.")
        if first_frame is not None and tuple(first_frame.shape[-2:]) != (height // 16, width // 16):
            h, w = first_frame.shape[-2:]
            raise ValueError(f"First frame is {16*w} × {16*h}, sampler is {width} × {height}. "
                             "Use matching dimensions in Encode First Frame and Sampler.")
        if ref_latents is not None:
            validate_reference_latents(ref_latents)
        t, a = lengths(seconds, fps)
        ref_tokens = reference_token_count(ref_latents)
        tokens = t * (height // 16) * (width // 16) + a + len(text) + ref_tokens
        device, interrupt = _prepare(activation_reserve(tokens))
        swap = plan_clip(swap, tokens, device, session)
        bar = ProgressBar(40 * steps)
        sol_attention = normalize_sol_config(sol_attention, has_references=ref_tokens > 0)
        with attention_backend_override("ck" if ck_attention else None), sol_attention_override(sol_attention):
            video, audio = sample(
                root, swap, text, width, height, seconds, fps, steps, seed, device,
                first_frame=first_frame, progress=bar.update_absolute, interrupt=interrupt,
                files=files, session=session, references=ref_latents,
            )
        return ((video, audio, float(fps), root / "audio_latent_stats.safetensors"),)


class MAGI2Decode:
    CATEGORY = "MAGI-2"
    RETURN_TYPES = ("IMAGE", "AUDIO", "FLOAT")
    RETURN_NAMES = ("images", "audio", "fps")
    FUNCTION = "decode"
    DESCRIPTION = "Decode video and stereo sound in separate stages. Connect all three outputs to Create Video."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "samples": ("MAGI2_SAMPLES",),
            "video_decoder": _choices("video_decoder"),
            "audio_decoder": _choices("audio_decoder"),
            "tile_size": ("INT", {"default": 512, "min": 0, "max": 2048, "step": 32,
                "tooltip": "Output tile size in pixels. Smaller tiles save VRAM. Zero starts with a full frame. The decoder retries smaller tiles on GPU memory errors."}),
        }}

    @classmethod
    def VALIDATE_INPUTS(cls, video_decoder=None, audio_decoder=None, tile_size=None):
        if tile_size is not None and (not isinstance(tile_size, int) or tile_size % 16 or tile_size == 16
                                      or not 0 <= tile_size <= 2048):
            return "Choose 0 for full-frame decoding or a multiple of 16 from 32 to 2048."
        return _check_paths(video_decoder=video_decoder, audio_decoder=audio_decoder)

    def decode(self, samples, video_decoder, audio_decoder, tile_size):
        from comfy.utils import ProgressBar
        from .backend.media import decode_audio, decode_video

        video, audio, fps, stats = samples
        video_path = _path("video_decoder", video_decoder)
        audio_path = _path("audio_decoder", audio_decoder)
        device, interrupt = _prepare(4)
        bar = ProgressBar(1)
        frames = decode_video(video_path, video, fps, device, tile_size=tile_size, interrupt=interrupt,
                              progress=bar.update_absolute)
        interrupt()
        sound = decode_audio(audio_path, stats, audio, device, interrupt=interrupt)
        bar.update(1)
        # The latent audio grid covers a whole number of 1024-sample windows.
        length = round(len(frames) * sound["sample_rate"] / fps)
        sound["waveform"] = sound["waveform"][..., :length].contiguous()
        return frames, sound, fps


class MAGI2BatchSampler:
    CATEGORY = "MAGI-2"
    RETURN_TYPES = ("MAGI2_SAMPLES",)
    RETURN_NAMES = ("samples",)
    OUTPUT_IS_LIST = (True,)
    FUNCTION = "run"
    DESCRIPTION = "Generate multiple seed variations in one pass sharing a single MoE weight stream (2-3x faster multi-seed rendering on consumer GPUs). Attention auto-selects SageAttention 3/2 or PyTorch cuDNN/Flash/Tiled; enable ck_attention to force Comfy Kitchen INT8 dense attention (CK), or connect MAGI-2 Sol Attention for block-sparse attention. Disconnected Sol keeps the existing dense path."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MAGI2_MODEL",),
            "text": ("MAGI2_TEXT",),
            **_dimensions(),
            "seconds": ("FLOAT", {"default": 5.0, "min": 0.1, "max": 30.0, "step": 0.1,
                "tooltip": "Clip length rounds up to the nearest supported frame count."}),
            "fps": ("FLOAT", {"default": 12.5, "min": 12.5, "max": 25.0, "step": 12.5, "round": 0.1,
                "tooltip": "12.5 fps (faster) or 25.0 fps (smoother motion; ~2x tokens)."}),
            "steps": ("INT", {"default": 16, "min": 1, "max": 100,
                "tooltip": "Euler denoising steps (16 is the standard MAGI-2 setting)."}),
            "seed": ("INT", {"default": 42, "min": 0, "max": 0xffffffffffffffff, "control_after_generate": True}),
            "batch_size": ("INT", {"default": 2, "min": 1, "max": 8,
                "tooltip": "Number of seed variations (seed, seed+1, ...) generated together sharing one disk/RAM weight pass."}),
        }, "optional": {
            "first_frame": ("MAGI2_FRAME",),
            "ref_latents": ("MAGI2_REF_LATENTS", {
                "tooltip": "Optional encoded R2V references from MAGI-2 Encode References.",
            }),
            "sol_attention": ("MAGI2_SOL_ATTENTION", {
                "tooltip": "Optional MAGI-2 Sol Attention settings. Connect to enable block-sparse Sol attention for every seed; disconnected keeps it off.",
            }),
            "ck_attention": ("BOOLEAN", {"default": False,
                "tooltip": "Use Comfy Kitchen INT8 dense attention (CK) for every seed, with MAGI-2's learned sink preserved exactly. Requires comfy-kitchen CUDA INT8 kernels; falls back if unavailable. Off keeps the existing auto/Sage/PyTorch selection."}),
        }}

    @classmethod
    def VALIDATE_INPUTS(cls, width=None, height=None, fps=None):
        if fps is not None and fps not in (12.5, 25.0):
            return "Choose 12.5 or 25 fps."
        return _check_dimensions(width, height)

    def run(self, model, text, width, height, seconds, fps, steps, seed, batch_size,
            first_frame=None, ref_latents=None, sol_attention=None, ck_attention=False):
        from comfy.utils import ProgressBar
        from .backend.references import reference_token_count, validate_reference_latents
        from .backend.sampler import lengths, sample_batch
        from .backend.memory import activation_reserve, plan_clip
        from .backend.attention import attention_backend_override, normalize_sol_config, sol_attention_override

        root, swap, files = model[:3]
        session = model[3] if len(model) > 3 else None
        if fps not in (12.5, 25.0):
            raise ValueError("Choose 12.5 or 25 fps.")
        if first_frame is not None and tuple(first_frame.shape[-2:]) != (height // 16, width // 16):
            h, w = first_frame.shape[-2:]
            raise ValueError(f"First frame is {16*w} × {16*h}, sampler is {width} × {height}. "
                             "Use matching dimensions in Encode First Frame and Sampler.")
        if ref_latents is not None:
            validate_reference_latents(ref_latents)
        t, a = lengths(seconds, fps)
        ref_tokens = reference_token_count(ref_latents)
        tokens = t * (height // 16) * (width // 16) + a + len(text) + ref_tokens
        device, interrupt = _prepare(activation_reserve(tokens, batch_size=batch_size))
        swap = plan_clip(swap, tokens, device, session, batch_size=batch_size)
        bar = ProgressBar(40 * steps)
        seeds = [seed + i for i in range(batch_size)]
        sol_attention = normalize_sol_config(sol_attention, has_references=ref_tokens > 0)
        with attention_backend_override("ck" if ck_attention else None), sol_attention_override(sol_attention):
            results = sample_batch(
                root, swap, text, width, height, seconds, fps, steps, seeds, device,
                first_frame=first_frame, progress=bar.update_absolute, interrupt=interrupt,
                files=files, session=session, references=ref_latents,
            )
        stats_path = root / "audio_latent_stats.safetensors"
        return ([(video, audio, float(fps), stats_path) for video, audio in results],)


_REGISTRY = [
    (MAGI2BlockSwap, "MAGI-2 Block Swap"),
    (MAGI2ModelLoader, "MAGI-2 Load Model"),
    (MAGI2TextEncode, "MAGI-2 Text Encode"),
    (MAGI2EncodeFrame, "MAGI-2 Encode First Frame"),
    (MAGI2ReferenceImage, "MAGI-2 Reference Image"),
    (MAGI2ReferenceVideo, "MAGI-2 Reference Video"),
    (MAGI2ReferenceAudio, "MAGI-2 Reference Audio"),
    (MAGI2EncodeReferences, "MAGI-2 Encode References"),
    (MAGI2SolAttention, "MAGI-2 Sol Attention"),
    (MAGI2Sampler, "MAGI-2 Sampler"),
    (MAGI2BatchSampler, "MAGI-2 Batch Sampler (Multi-Seed)"),
    (MAGI2Decode, "MAGI-2 Decode Video and Audio"),
]
NODE_CLASS_MAPPINGS = {cls.__name__: cls for cls, _ in _REGISTRY}
NODE_DISPLAY_NAME_MAPPINGS = {cls.__name__: title for cls, title in _REGISTRY}
