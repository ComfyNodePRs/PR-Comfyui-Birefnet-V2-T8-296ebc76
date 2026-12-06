"""Compare the standalone network to the upstream author and ComfyUI code."""
import argparse
import importlib
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

PLUGIN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PLUGIN.parent))
pipeline = importlib.import_module(f"{PLUGIN.name}.inference")
weights = importlib.import_module(f"{PLUGIN.name}.weights")


def compare(left, right):
    assert left.shape == right.shape, (left.shape, right.shape)
    err = (left - right).abs()
    return {"max_abs": err.max().item(), "mae": err.mean().item()}


def author(args, x):
    sys.path.insert(0, str(args.author_root.resolve()))
    from configs.config import config
    from models.birefnet_v2 import BiRefNetV2

    state = weights.read_checkpoint(args.weight)
    _, backbone = weights.detect(state)
    config.bb = backbone
    config.lateral_channels_in_collection = weights.BiRefNetV2Config(bb=backbone).lateral_channels_in_collection
    config.size = config.ir_size = (args.width, args.height)
    model = BiRefNetV2(bb_pretrained=False)
    model.load_state_dict(state, strict=True)
    model.eval().cuda()
    normalized, _ = pipeline.prepare(x, (args.height, args.width), "Author evaluation", "Stretch")
    output_ref = model(normalized.cuda())[-1].float().cpu()
    del model
    owned, _, _ = weights.build_model(args.weight)
    output = owned.to(device="cuda", dtype=torch.float32)(normalized.cuda(), config.size, config.ir_size)[-1].cpu()
    return compare(output, output_ref)


def comfy(args, x):
    if args.width != args.height:
        raise ValueError("The official ComfyUI baseline uses a square network input.")
    sys.path.insert(0, str(args.comfy_root.resolve()))
    import comfy.bg_removal_model as core
    import comfy.model_management as mm
    # Packed and separate QKV projections may select different TF32 kernels.
    # Keep the comparison in full FP32 to isolate functional differences.
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False

    with patch.object(mm, "should_use_bf16", return_value=False):
        model = core.load(str(args.weight.resolve()))
    assert model is not None
    ref = model.encode_image(x, image_size=args.width).float().cpu()
    runner = pipeline.Runner(args.weight, device="cuda", precision="FP32", memory="Keep loaded")
    got, _ = runner.predict(x, pipeline.Options(width=args.width, height=args.height))
    stats = compare(got, ref)
    positive, reference = got >= .5, ref >= .5
    union = (positive | reference).sum().item()
    stats["iou_at_0.5"] = (positive & reference).sum().item() / union if union else 1.
    return stats


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weight", required=True, type=Path)
    p.add_argument("--image", required=True, type=Path)
    p.add_argument("--width", default=512, type=int)
    p.add_argument("--height", default=512, type=int)
    p.add_argument("--report", type=Path, required=True)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--author-root", type=Path)
    src.add_argument("--comfy-root", type=Path)
    args = p.parse_args()
    with Image.open(args.image) as image:
        image.thumbnail((768, 768))
        x = torch.from_numpy(np.array(image.convert("RGB"))).float().unsqueeze(0).div_(255)
    with torch.inference_mode():
        stats = author(args, x) if args.author_root else comfy(args, x)
    print(stats)
    args.report.write_text(json.dumps(stats, indent=2) + "\n")
    if args.comfy_root:
        # ComfyUI registers separate Q/K/V kernels and fuses several decoder operations.
        passed = stats["max_abs"] < .0003 and stats["mae"] < 1e-6 and stats["iou_at_0.5"] > .999
    else:
        passed = stats["max_abs"] < .0001
    if not passed:
        raise AssertionError(stats)


if __name__ == "__main__":
    main()
