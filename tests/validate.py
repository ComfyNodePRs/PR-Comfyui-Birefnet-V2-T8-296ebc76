"""Validate real checkpoints and path-specific masks on a supplied sample image."""
import argparse
import gc
import importlib
import json
from pathlib import Path
import sys
from time import perf_counter, sleep
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageOps
import torch

PLUGIN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PLUGIN.parent))
core = importlib.import_module(f"{PLUGIN.name}.inference")
post = importlib.import_module(f"{PLUGIN.name}.postprocess")
load = importlib.import_module(f"{PLUGIN.name}.weights")
metric = importlib.import_module(f"{PLUGIN.name}.metrics")
refine = importlib.import_module(f"{PLUGIN.name}.refine")
PAIRED = {"dis5k": "BiRefNet-V2-DIS5K", "cod": "BiRefNet-V2-COD",
          "hrsod": "BiRefNet-V2-HRSOD", "lite-dis5k": "BiRefNet-V2_lite-DIS5K"}


def get_tag(path):
    return Path(path).stem.removeprefix("birefnet_v2_").removesuffix("_bf16").replace("_", "-")


def pair_for(root, path):
    return root / "author" / PAIRED[get_tag(path)] / "model.safetensors"


def diffs(a, b):
    return {
        "mae": (a - b).abs().mean().item(),
        "max_abs": (a - b).abs().max().item(),
        "iou_at_0.5": ((a > .5) & (b > .5)).sum().item() / max(1, ((a > .5) | (b > .5)).sum().item()),
    }


def verify_geometry(x, runner):
    y, report = runner.predict(x, core.Options(width=320, height=224, profile="HF demo",
                                                decoder_width=256, decoder_height=320,
                                                geometry="Fit and pad"))
    assert y.shape == x.shape[:3] and y.isfinite().all()
    rgba, alpha, transparency, _ = post.cutout(x, y, foreground_radius=90, feather=3, offset=2, guided_radius=3)
    assert torch.allclose(rgba[..., 3], alpha) and torch.allclose(transparency, 1-alpha)
    assert rgba.shape[-1] == 4
    binary = post.cutout(x, y, mode="Binary", input_mask="Transparency")[1]
    assert torch.equal(binary, (y <= .5).float())
    truth = (y >= .5).float()
    for task in metric.TASKS:
        result = metric.evaluate_masks(truth, truth, task)
        assert result["mae"] == 0 and result["iou_at_0.5"] == 1
    tiles = refine.refine_tiles(runner, x, y, tile=384, overlap=96, resolution=224)
    assert tiles.shape == y.shape and tiles.isfinite().all()
    smooth = post.TemporalMasks(.5)
    array = (x[0] * 255).byte().numpy()
    mask = y[0].numpy()
    assert np.array_equal(smooth.step(array, mask), mask)
    assert np.allclose(smooth.step(array, mask), mask, atol=2e-5)
    original_forward = runner._forward

    def limited_forward(image, *args):
        if len(image) > 1:
            raise torch.OutOfMemoryError("Injected out-of-memory for batch fallback testing")
        return original_forward(image, *args)

    with patch.object(runner, "_forward", limited_forward):
        retried, stats = runner.predict(x.expand(2, *x.shape[1:]),
                                        core.Options(width=224, height=224, batch_size=2))
    assert retried.shape[0] == 2 and torch.equal(retried[0], retried[1])
    assert stats["events"] == ["OOM: retried with batch 1"]
    report["verified_batch_fallback"] = stats["events"][0]
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--image", type=Path, required=True)
    ap.add_argument("--report", type=Path, required=True)
    ap.add_argument("--only", choices=("all", "ready", "7b", "lite"), default="all")
    ap.add_argument("--watch", action="store_true", help="Validate each file when the downloader promotes it")
    ap.add_argument("--all-profiles", action="store_true", help="Run the other two preprocessing paths on every file")
    opts = ap.parse_args()
    with Image.open(opts.image) as image:
        img = ImageOps.exif_transpose(image).convert("RGB")
        img.thumbnail((768, 768))
        x = torch.from_numpy(np.array(img)).float()[None].div_(255)
    starter = opts.weights / "author/BiRefNet-V2_lite-DIS5K/model.safetensors"
    reports = {}
    if opts.only != "7b":
        reports["geometry_and_filters"] = verify_geometry(x, core.Runner(starter, device="cuda", memory="Keep loaded"))
        gc.collect()
        torch.cuda.empty_cache()

    manifest = json.loads((PLUGIN / "models.json").read_text(encoding="utf-8-sig"))
    files = [m["path"] for m in manifest]
    files += ["release/BiRefNet-V2-DIS-bb_dino_v3_7b-epoch_32.pth"]
    remaining = [p for p in files if not (opts.weights / p).exists()]
    if opts.only == "all" and remaining and not opts.watch:
        raise FileNotFoundError(remaining)
    opts.report.parent.mkdir(parents=True, exist_ok=True)
    report_every = lambda: opts.report.write_text(json.dumps(reports, indent=2) + "\n", encoding="utf-8")
    author_masks = {}
    pending = [p for p in files if (
        opts.only == "all"
        or opts.only == "7b" and "_7b-" in p
        or opts.only == "ready" and "_7b-" not in p and (opts.weights / p).exists()
        or opts.only == "lite" and ("lite" in p or "s_plus" in p) and (opts.weights / p).exists()
    )]
    while pending:
        available = [p for p in pending if (opts.weights / p).exists() and (
            not opts.watch or not p.startswith("comfy/") or pair_for(opts.weights, p).exists()
        )]
        if not available:
            if not opts.watch:
                raise FileNotFoundError(pending)
            sleep(15)
            continue
        rel = available[0]
        path = opts.weights / rel
        seven = "_7b-" in rel
        pending.remove(rel)
        config = core.Options(width=256 if seven else 512, height=256 if seven else 512, oom="Fail")
        runner = core.Runner(path, device="cuda", precision="auto" if seven else "FP32", memory="Keep loaded")
        start = perf_counter()
        mask, report = runner.predict(x, config)
        assert mask.shape == x.shape[:3] and mask.isfinite().all()
        assert mask.max() > .02 and mask.min() < .98, (rel, mask.min(), mask.max())
        if rel.startswith("author/"):
            author_masks[rel.split("/")[1].replace("BiRefNet-V2", "").strip("_-").casefold()] = mask
        if rel.startswith("comfy/"):
            tag = get_tag(rel)
            if tag not in author_masks:
                author_path = pair_for(opts.weights, rel)
                if author_path.is_file():
                    baseline = core.Runner(author_path, device="cuda", precision="FP32")
                    author_masks[tag], _ = baseline.predict(x, config)
            if tag in author_masks:
                comparison = diffs(mask, author_masks[tag])
                assert comparison["max_abs"] < 1e-4, (rel, comparison)
                report["same_author_weights"] = comparison
        if seven:
            alpha = post.cutout(x, mask)[0][0]
            rendered = Image.fromarray((alpha.numpy() * 255).round().astype(np.uint8))
            rendered.save(opts.report.with_name("7b-cutout.png"))
        if opts.all_profiles:
            from dataclasses import replace

            report["other_paths"] = {}
            for profile in ("Author evaluation", "HF demo"):
                check, path_report = runner.predict(x, replace(config, profile=profile))
                assert check.shape == x.shape[:3] and check.isfinite().all() and check.max() > .02
                report["other_paths"][profile] = path_report["mask_range"]
        report["test_elapsed"] = perf_counter() - start
        reports[rel] = report
        report_every()
        print(rel, report["backbone"], report["mask_range"], flush=True)
        del runner
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
