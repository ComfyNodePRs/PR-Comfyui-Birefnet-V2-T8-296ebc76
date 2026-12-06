"""ComfyUI nodes for model loading, segmentation, and alpha processing."""
import json
import os
from pathlib import Path

import folder_paths
import numpy as np
import torch
from comfy.model_management import throw_exception_if_processing_interrupted
from comfy.utils import ProgressBar

from .inference import GEOMETRY, PROFILES, Options, Runner
from .postprocess import TemporalMasks, cutout, match_mask, rgb_image, validate_image
from .refine import refine_tiles

CATEGORY = "image/BiRefNet V2"
MODEL_SOCKET = "BIREFNET_V2_MODEL"

if "background_removal" not in folder_paths.folder_names_and_paths:
    folder_paths.folder_names_and_paths["background_removal"] = (
        [str(Path(folder_paths.models_dir) / "background_removal")], {".safetensors", ".pth"},
    )


def _weight_name(name):
    return name.replace("\\", "/")


def local_weights():
    paths = {}
    for name in folder_paths.get_filename_list("background_removal"):
        if Path(name).suffix.lower() in (".safetensors", ".pth"):
            path = folder_paths.get_full_path("background_removal", name)
            if path:
                paths.setdefault(_weight_name(name), Path(path))
    local = Path(os.environ.get("BIREFNET_V2_WEIGHTS", Path(__file__).parent.parent / "weights"))
    if local.is_dir():
        for p in local.rglob("*"):
            if p.is_file() and p.suffix.lower() in (".safetensors", ".pth"):
                paths.setdefault(p.relative_to(local).as_posix(), p)
    return paths


def _model_inputs():
    models = list(local_weights())
    models.sort(key=lambda name: (
        0 if Path(name).name == "birefnet_v2_dis5k_bf16.safetensors"
        else 1 if "birefnet-v2-dis5k" in name.casefold()
        else 2, name.casefold(),
    ))
    return {
        "weight": (models or ["(no weights found)"],),
        "device": (["auto", "cuda", "cpu", "mps"], {"default": "auto", "advanced": True}),
        "precision": (["auto", "FP32", "BF16 mixed", "BF16 direct", "BF16 weights"], {"advanced": True}),
        "memory": (["Offload", "Keep loaded"], {"advanced": True}),
    }


def _int(default, min_value, max_value, step=1, advanced=False):
    return ("INT", {"default": default, "min": min_value, "max": max_value, "step": step, "advanced": advanced})


def _float(default, min_value=0., max_value=1.):
    return ("FLOAT", {"default": default, "min": min_value, "max": max_value, "step": .01})


def _predict_inputs():
    return {
        "profile": (list(PROFILES),),
        "width": _int(1024, 32, 16384, 32),
        "height": _int(1024, 32, 16384, 32),
        "geometry": (list(GEOMETRY),),
        "native_limit": _int(2048, 32, 16384, 32, True),
        "decoder_width": _int(0, 0, 16384, 32, True),
        "decoder_height": _int(0, 0, 16384, 32, True),
        "batch_size": _int(1, 1, 64, advanced=True),
        "oom": (["Reduce batch", "Reduce batch and size", "Fail"], {"advanced": True}),
        "augmentation": (["Off", "Horizontal flip", "Multiscale"], {"advanced": True}),
    }


def _runner(weight, device, precision, memory):
    path = local_weights().get(_weight_name(weight))
    if path is None:
        raise FileNotFoundError("Add a BiRefNet V2 checkpoint to models/background_removal or BIREFNET_V2_WEIGHTS.")
    return Runner(path, device, precision, memory)


def _changed(weight):
    if weight is None:
        # ComfyUI fingerprints linked inputs before their values are available.
        return float("nan")
    path = local_weights().get(_weight_name(weight))
    if path is None:
        return weight
    st = path.stat()
    return str(path.resolve()), st.st_size, st.st_mtime_ns


def _validate_weight(weight):
    if weight is None:  # A connected input is resolved only at execution time.
        return True
    if _weight_name(weight) in local_weights():
        return True
    return f"BiRefNet V2 checkpoint is unavailable: {weight}"


def _progress(total):
    bar = ProgressBar(total)
    return lambda done, count: bar.update_absolute(done, count)


def _predict(model, image, settings):
    return model.predict(image, Options(**settings), _progress(len(image)), throw_exception_if_processing_interrupted)


def _compile_input():
    return (["Off", "Inductor", "AOT eager"], {"default": "Off", "advanced": True})


def _with_source_alpha(image, input_transparency):
    if input_transparency is None:
        return image
    alpha = 1 - match_mask(input_transparency, image)
    return torch.cat((rgb_image(image), alpha[..., None].to(image)), dim=-1)


class Load:
    CATEGORY = CATEGORY
    RETURN_TYPES = (MODEL_SOCKET,)
    RETURN_NAMES = ("model",)
    FUNCTION = "load"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": _model_inputs()}

    @classmethod
    def IS_CHANGED(cls, weight, **kwargs):
        return _changed(weight)

    @classmethod
    def VALIDATE_INPUTS(cls, weight):
        return _validate_weight(weight)

    def load(self, weight, device, precision, memory):
        return (_runner(weight, device, precision, memory),)


class Segment:
    CATEGORY = CATEGORY
    RETURN_TYPES = ("MASK", "MASK", "STRING")
    RETURN_NAMES = ("foreground_mask", "transparency_mask", "report")
    FUNCTION = "segment"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"model": (MODEL_SOCKET,), "image": ("IMAGE",), **_predict_inputs()},
                "optional": {"compile_mode": _compile_input()}}

    def segment(self, model, image, **settings):
        mask, report = _predict(model, image, settings)
        return mask, 1 - mask, json.dumps(report, ensure_ascii=False, indent=2)


class Remove:
    CATEGORY = CATEGORY
    RETURN_TYPES = ("IMAGE", "MASK", "MASK", "IMAGE", "STRING")
    RETURN_NAMES = ("rgba", "foreground_mask", "transparency_mask", "composite", "report")
    FUNCTION = "remove"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE",), **_model_inputs(), **_predict_inputs(),
            "color": ("STRING", {"default": "#FFFFFF"}),
            "foreground": (["Profile default", "Preserve RGB", "Estimate colors"],),
            "source_alpha": (["Multiply", "Replace"],),
        }, "optional": {"background": ("IMAGE",), "input_transparency": ("MASK",),
                        "compile_mode": _compile_input()}}

    @classmethod
    def IS_CHANGED(cls, weight, **kwargs):
        return _changed(weight)

    @classmethod
    def VALIDATE_INPUTS(cls, weight):
        return _validate_weight(weight)

    def remove(self, image, weight, device, precision, memory, color, foreground,
               source_alpha, background=None, input_transparency=None, **settings):
        key = (_changed(weight), device, precision, memory)
        if getattr(self, "_model_key", None) != key:
            self._model = _runner(weight, device, precision, memory)
            self._model_key = key
        runner = self._model
        image = _with_source_alpha(image, input_transparency)
        mask, report = _predict(runner, image, settings)
        refine = foreground == "Estimate colors" or (foreground == "Profile default" and settings.get("profile") == "HF demo")
        rgba, _, _, composite = cutout(image, mask, source_alpha=source_alpha,
                                       foreground_radius=90 if refine else 0, background=background, color=color)
        return rgba, mask, 1 - rgba[..., 3], composite, json.dumps(report, ensure_ascii=False, indent=2)


class Matte:
    CATEGORY = CATEGORY
    RETURN_TYPES = ("IMAGE", "MASK", "MASK", "IMAGE")
    RETURN_NAMES = ("rgba", "processed_mask", "transparency_mask", "composite")
    FUNCTION = "apply"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE",),
            "mask": ("MASK",),
            "input_mask": (["Foreground", "Transparency"],),
            "mode": (["Soft", "Binary"],),
            "threshold": _float(.5),
            "offset": _int(0, -128, 128),
            "feather": _int(0, 0, 128),
            "guided_radius": _int(0, 0, 128),
            "foreground_radius": _int(0, 0, 256),
            "source_alpha": (["Multiply", "Replace"],),
            "color": ("STRING", {"default": "#FFFFFF"}),
        }, "optional": {"background": ("IMAGE",), "input_transparency": ("MASK",)}}

    def apply(self, image, mask, input_transparency=None, **settings):
        return cutout(_with_source_alpha(image, input_transparency), mask, **settings)


class Tile:
    CATEGORY = CATEGORY
    RETURN_TYPES = ("MASK",)
    RETURN_NAMES = ("refined_foreground_mask",)
    FUNCTION = "apply"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": (MODEL_SOCKET,), "image": ("IMAGE",), "coarse": ("MASK",),
            "tile": _int(768, 64, 4096, 32), "overlap": _int(192, 1, 4095),
            "strength": _float(.75), "resolution": _int(768, 32, 4096, 32),
        }}

    def apply(self, model, image, coarse, **settings):
        return (refine_tiles(model, image, coarse, **settings, progress=_progress(1),
                             interrupt=throw_exception_if_processing_interrupted),)


class VideoStabilize:
    CATEGORY = CATEGORY
    RETURN_TYPES = ("MASK",)
    RETURN_NAMES = ("stabilized_foreground_mask",)
    FUNCTION = "stabilize"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"frames": ("IMAGE",), "mask": ("MASK",),
                             "strength": _float(.55), "scene_cut": _float(.24)}}

    def stabilize(self, frames, mask, strength, scene_cut):
        validate_image(frames, "Frames")
        masks = match_mask(mask, frames).cpu().numpy()
        images = (frames.clamp(0, 1) * 255).round().byte().cpu().numpy()
        smoother = TemporalMasks(strength, scene_cut)
        results = []
        progress = _progress(len(images))
        for i, (image, seed) in enumerate(zip(images, masks, strict=True), 1):
            throw_exception_if_processing_interrupted()
            results.append(smoother.step(image, seed))
            progress(i, len(images))
        return (torch.from_numpy(np.stack(results)),)


class Evaluate:
    CATEGORY = CATEGORY
    RETURN_TYPES = ("STRING", "FLOAT", "FLOAT")
    RETURN_NAMES = ("metrics", "mae", "iou_at_0_5")
    FUNCTION = "evaluate"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"prediction": ("MASK",), "ground_truth": ("MASK",),
                             "task": (["DIS5K", "COD", "HRSOD", "Matting"],)}}

    def evaluate(self, prediction, ground_truth, task):
        from .metrics import evaluate_masks
        result = evaluate_masks(prediction, ground_truth, task)
        return json.dumps(result, ensure_ascii=False, indent=2), result["mae"], result["iou_at_0.5"]


NODE_CLASS_MAPPINGS = {
    "BiRefNetV2Load": Load,
    "BiRefNetV2Segment": Segment,
    "BiRefNetV2Remove": Remove,
    "BiRefNetV2Matte": Matte,
    "BiRefNetV2TileRefine": Tile,
    "BiRefNetV2VideoStabilize": VideoStabilize,
    "BiRefNetV2Evaluate": Evaluate,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "BiRefNetV2Load": "BiRefNet V2 · Load Model",
    "BiRefNetV2Segment": "BiRefNet V2 · Segment",
    "BiRefNetV2Remove": "BiRefNet V2 · Remove Background",
    "BiRefNetV2Matte": "BiRefNet V2 · Refine and Composite",
    "BiRefNetV2TileRefine": "BiRefNet V2 · Refine with Tiles",
    "BiRefNetV2VideoStabilize": "BiRefNet V2 · Stabilize Video Masks",
    "BiRefNetV2Evaluate": "BiRefNet V2 · Evaluate Masks",
}
