"""Image preprocessing, device policy, and mask restoration."""
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from threading import RLock
from time import perf_counter

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from .postprocess import validate_image
from .weights import build_model

PROFILES = ("ComfyUI", "Author evaluation", "HF demo")
GEOMETRY = ("Stretch", "Fit and pad", "Native aligned")
RESAMPLING = Image.Resampling
_RUN_LOCK = RLock()


@dataclass(frozen=True)
class Options:
    profile: str = "ComfyUI"
    width: int = 1024
    height: int = 1024
    geometry: str = "Stretch"
    decoder_width: int = 0
    decoder_height: int = 0
    batch_size: int = 1
    oom: str = "Reduce batch"
    augmentation: str = "Off"
    native_limit: int = 2048
    compile_mode: str = "Off"

    def __post_init__(self):
        if self.profile not in PROFILES or self.geometry not in GEOMETRY:
            raise ValueError("Unknown preprocessing mode.")
        for side in (self.width, self.height, self.native_limit):
            if side < 32 or side % 32:
                raise ValueError("Network dimensions must be positive multiples of 32.")
        if bool(self.decoder_width) != bool(self.decoder_height):
            raise ValueError("Set both decoder dimensions or leave them both at zero.")
        if self.decoder_width and any(d < 32 or d % 32 for d in (self.decoder_width, self.decoder_height)):
            raise ValueError("Decoder dimensions must be positive multiples of 32.")
        if self.batch_size < 1:
            raise ValueError("Batch size must be positive.")
        if self.compile_mode not in ("Off", "Inductor", "AOT eager"):
            raise ValueError("Unknown compilation mode.")
        if self.compile_mode != "Off" and self.oom == "Reduce batch and size":
            raise ValueError("Compile with fixed network dimensions. Turn off size fallback or compilation.")


def _resize_color(image, hw, profile):
    if profile == "ComfyUI":
        if image.shape[-2:] != hw:
            image = F.interpolate(image, hw, mode="bicubic", antialias=True, align_corners=False)
        return (image.clamp(0, 1) * 255).round() / 255
    rgb = (image.movedim(1, -1).cpu().clamp(0, 1) * 255).round().byte().numpy()
    w, h = hw[::-1]
    if profile == "Author evaluation":
        rgb = [cv2.resize(frame, (w, h), interpolation=cv2.INTER_LINEAR) for frame in rgb]
    else:
        rgb = [np.asarray(Image.fromarray(frame).resize((w, h), RESAMPLING.BILINEAR)) for frame in rgb]
    return torch.from_numpy(np.stack(rgb)).movedim(-1, 1).float().div_(255)


def _image_rgb(image, mode):
    x = image.detach().movedim(-1, 1).float()
    if x.shape[1] == 1:
        return x.expand(-1, 3, -1, -1)
    if x.shape[1] == 4 and mode == "HF demo":
        return x[:, :3] * x[:, 3:4] + (1 - x[:, 3:4])
    return x[:, :3]


def prepare(image, hw, profile, geometry):
    x = _image_rgb(image, profile)
    h, w = hw
    if geometry == "Fit and pad":
        oh, ow = x.shape[-2:]
        scale = min(h / oh, w / ow)
        ih, iw = max(1, round(oh * scale)), max(1, round(ow * scale))
        top, left = (h - ih) // 2, (w - iw) // 2
        resized = _resize_color(x, (ih, iw), profile)
        resized = F.pad(resized, (left, w - iw - left, top, h - ih - top), mode="replicate")
        region = top, left, ih, iw
    else:
        resized = _resize_color(x, hw, profile)
        region = None
    mean = resized.new_tensor((.485, .456, .406)).view(1, 3, 1, 1)
    std = resized.new_tensor((.229, .224, .225)).view(1, 3, 1, 1)
    return (resized - mean) / std, region


def restore(logits, hw, profile, region, input_hw):
    if region is not None:
        top, left, h, w = region
        if logits.shape[-2:] != input_hw:
            logits = F.interpolate(logits, input_hw, mode="bilinear", align_corners=True)
        logits = logits[..., top:top+h, left:left+w]
    if profile == "ComfyUI":
        return F.interpolate(logits, hw, mode="bicubic", align_corners=False).sigmoid()[:, 0]
    probability = logits.sigmoid()
    if profile == "Author evaluation":
        return F.interpolate(probability, hw, mode="bilinear", align_corners=True)[:, 0]
    w, h = hw[::-1]
    gray = (probability[:, 0] * 255).byte().cpu().numpy()
    result = np.stack([np.asarray(Image.fromarray(g).resize((w, h), RESAMPLING.BICUBIC)) for g in gray])
    return torch.from_numpy(result).float().div_(255)


def _align(value, limit):
    return min(limit, max(32, round(value / 32) * 32))


def get_sizes(o, source_hw):
    h, w = source_hw
    if o.geometry == "Native aligned":
        scale = min(1., o.native_limit / max(h, w))
        size = (_align(w * scale, o.native_limit), _align(h * scale, o.native_limit))
    else:
        size = o.width, o.height
    decoder = (o.decoder_width, o.decoder_height) if o.decoder_width else size
    return size, decoder


def _less(size):
    reduced = tuple(max(32, (int(x * .75) // 32) * 32) for x in size)
    return reduced


class Runner:
    def __init__(self, path, device="auto", precision="auto", memory="Offload"):
        if precision not in ("auto", "FP32", "BF16 mixed", "BF16 weights", "BF16 direct"):
            raise ValueError(f"Unknown precision: {precision}")
        if memory not in ("Offload", "Keep loaded"):
            raise ValueError(f"Unknown memory policy: {memory}")
        self.path = Path(path)
        self.device_option = device
        self.precision = precision
        self.memory = memory
        self.model = None
        self._compiled = {}

    def _device(self):
        if self.device_option == "auto":
            try:
                import comfy.model_management as mm
            except ImportError:
                mm = None
            if mm is not None:
                return torch.device(mm.get_torch_device())
            if torch.cuda.is_available():
                return torch.device("cuda")
            if torch.backends.mps.is_available():
                return torch.device("mps")
            return torch.device("cpu")
        target = torch.device(self.device_option)
        if target.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was selected but is unavailable.")
        if target.type == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("MPS was selected but is unavailable.")
        return target

    def _precision(self, device):
        if self.precision == "FP32":
            return "FP32"
        if device.type == "cuda":
            with torch.cuda.device(device):
                if torch.cuda.is_bf16_supported(including_emulation=False):
                    return self.precision
        if self.precision == "auto":
            return "FP32"
        raise ValueError("Selected BF16 mode requires a CUDA device with native BF16 support.")

    def _forward(self, rgb, device, actual_precision, size, decoder, compile_mode):
        low_storage = actual_precision in ("BF16 weights", "BF16 direct")
        dtype = torch.bfloat16 if low_storage else torch.float32
        ctx = (torch.autocast("cuda", dtype=torch.bfloat16)
               if actual_precision in ("BF16 weights", "BF16 mixed") else nullcontext())
        network = self.model
        if compile_mode != "Off":
            if compile_mode not in self._compiled:
                backend = "inductor" if compile_mode == "Inductor" else "aot_eager"
                self._compiled[compile_mode] = torch.compile(self.model, backend=backend, dynamic=False)
            network = self._compiled[compile_mode]
        with ctx:
            return network(rgb.to(device=device, dtype=dtype), size, decoder)[-1]

    @torch.inference_mode()
    def predict(self, image, options=None, progress=None, interrupt=None):
        o = options or Options()
        validate_image(image)
        with _RUN_LOCK:
            return self._predict(image, o, progress, interrupt)

    def _predict(self, image, o, progress, interrupt):
        start = perf_counter()
        if interrupt is not None:
            interrupt()
        device = self._device()
        precision = self._precision(device)
        if self.model is None:
            self.model, self.layout, self.backbone = build_model(self.path)
        if precision == "auto":
            precision = "BF16 weights" if self.backbone == "dino_v3_7b" else "BF16 mixed"
        dtype = torch.bfloat16 if precision in ("BF16 weights", "BF16 direct") else torch.float32
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        forward_seconds = 0.0
        hw = tuple(image.shape[1:3])
        size, decoder = get_sizes(o, hw)
        count = image.shape[0]
        batch = min(o.batch_size, count)
        output, events = [], []
        actual_sizes = []

        def protect_forward(frames, sz, ir, flip=False):
            if interrupt is not None:
                interrupt()
            if o.profile == "ComfyUI":
                frames = frames.to(device=device, dtype=torch.float32)
            rgb, region = prepare(frames, sz[::-1], o.profile, o.geometry)
            if flip:
                rgb = rgb.flip((-1,))
            since = perf_counter()
            pred = self._forward(rgb, device, precision, sz, ir, o.compile_mode)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            elapsed = perf_counter() - since
            if interrupt is not None:
                interrupt()
            if not torch.isfinite(pred).all():
                raise FloatingPointError(f"Non-finite BiRefNet V2 logits ({device}, {precision}, {sz}).")
            if flip:
                pred = pred.flip((-1,))
            return restore(pred, hw, o.profile, region, sz[::-1]).cpu(), elapsed

        if interrupt is not None:
            interrupt()
        try:
            self.model.to(device=device, dtype=dtype)
            i = 0
            while i < count:
                data = image[i:i+batch]
                try:
                    pred, elapsed = protect_forward(data, size, decoder)
                    if o.augmentation == "Horizontal flip":
                        aug, t = protect_forward(data, size, decoder, flip=True)
                        pred, elapsed = (pred + aug) / 2, elapsed + t
                    elif o.augmentation == "Multiscale":
                        smaller = _less(size)
                        aug, t = protect_forward(data, smaller, _less(decoder))
                        pred, elapsed = (pred + aug) / 2, elapsed + t
                except torch.OutOfMemoryError:
                    if o.oom != "Fail" and batch > 1:
                        batch = max(1, batch // 2)
                        events.append(f"OOM: retried with batch {batch}")
                    elif o.oom == "Reduce batch and size" and (_less(size), _less(decoder)) != (size, decoder):
                        size, decoder = _less(size), _less(decoder)
                        events.append(f"OOM: retried at {size[0]}x{size[1]} / {decoder[0]}x{decoder[1]}")
                    else:
                        raise
                else:
                    forward_seconds += elapsed
                    output.append(pred)
                    actual_sizes.append({"from": i, "count": len(data), "size": size, "decoder_size": decoder})
                    i += len(data)
                    if progress is not None:
                        progress(i, count)
                    continue
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            mask = torch.cat(output).clamp_(0, 1)
            peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
        finally:
            if self.memory == "Offload":
                self.model.to("cpu")
        minimum, maximum = torch.aminmax(mask)
        flat = mask.flatten(1)
        empty = (flat.amax(1) < 1e-4).nonzero().flatten().tolist()
        full = (flat.amin(1) > 1 - 1e-4).nonzero().flatten().tolist()
        if empty:
            events.append(f"Foreground probability below 0.0001 across image indices {empty}.")
        if full:
            events.append(f"Foreground probability above 0.9999 across image indices {full}.")
        report = {
            "file": self.path.name, "checkpoint_path": str(self.path.resolve()),
            "layout": self.layout, "backbone": self.backbone,
            "device": str(device), "precision": precision, "profile": o.profile,
            "compile_mode": o.compile_mode,
            "geometry": o.geometry, "source_width": hw[1], "source_height": hw[0],
            "images": count, "batches": actual_sizes, "forward_seconds": round(forward_seconds, 4),
            "elapsed_seconds": round(perf_counter() - start, 4), "cuda_peak_allocated_bytes": peak,
            "mask_range": [float(minimum), float(maximum)], "events": events,
            "torch": torch.__version__,
        }
        return mask, report
