"""Batch images, stream video masks, evaluate datasets, and run upstream training."""
import argparse
from collections import defaultdict
from contextlib import contextmanager
from glob import escape
import importlib
import json
from math import isfinite
from os.path import commonpath
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from urllib.parse import urlsplit
from zipfile import ZipFile

from filelock import FileLock

PLUGIN = Path(__file__).resolve().parent
sys.path.insert(0, str(PLUGIN.parent))
PKG = PLUGIN.name
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff", ".tif"}
VIDEO_EXTS = {".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4v"}
_OLD_VIDEO_STAGE = re.compile(r"\.mask(?:_\d+)?\.partial\.mp4$", re.IGNORECASE)


def _module(name):
    return importlib.import_module(f"{PKG}.{name}")


def _generated_media(output_root):
    generated = set()
    for report in output_root.glob("inference_report*.json"):
        try:
            records = json.loads(report.read_text(encoding="utf-8-sig"))["inputs"]
        except (OSError, ValueError, KeyError, TypeError):
            continue
        if not isinstance(records, list):
            continue
        for record in records:
            if not isinstance(record, dict):
                continue
            for key in ("output", "rgba"):
                relative = record.get(f"relative_{key}")
                if isinstance(relative, str):
                    path = (output_root / relative).resolve()
                elif isinstance(record.get(key), str):
                    path = Path(record[key]).resolve()
                else:
                    continue
                if path.is_relative_to(output_root):
                    generated.add(path)
    return generated


def _groups(inputs, active_lists=frozenset(), output_root=None, generated=None):
    for item in map(Path, inputs):
        if item.is_dir():
            source = item.resolve()
            nested_output = output_root is not None and output_root != source and output_root.is_relative_to(source)
            overlaps_output = output_root is not None and source.is_relative_to(output_root)
            if overlaps_output and generated is None:
                generated = _generated_media(output_root)
            for path in sorted(item.rglob("*")):
                if path.suffix.lower() in IMAGE_EXTS | VIDEO_EXTS and path.is_file():
                    if any(part.startswith(".birefnet-staging-") for part in path.relative_to(item).parts[:-1]):
                        continue
                    if nested_output and path.resolve().is_relative_to(output_root):
                        continue
                    if overlaps_output and path.resolve() in generated:
                        continue
                    if overlaps_output and _OLD_VIDEO_STAGE.search(path.name):
                        continue
                    yield path, path.relative_to(item)
        elif item.suffix.lower() == ".txt":
            full = item.resolve()
            if full in active_lists:
                raise ValueError(f"File list refers to itself: {item}")
            lines = [x.strip() for x in item.read_text(encoding="utf-8-sig").splitlines()]
            files = [item.parent / Path(x) for x in lines if x and not x.startswith("#")]
            yield from _groups(files, active_lists | {full}, output_root, generated)
        elif item.is_file() and item.suffix.lower() in IMAGE_EXTS | VIDEO_EXTS:
            yield item, Path(item.name)
        else:
            raise ValueError(f"Unsupported or missing input: {item}")


def _output(root, path):
    target = root / path
    target.parent.mkdir(parents=True, exist_ok=True)
    for i in range(10000):
        candidate = target if not i else target.with_stem(f"{target.stem}_{i}")
        if not candidate.exists():
            return candidate
    raise FileExistsError(target)


def _unique_inputs(inputs, urls, output_root):
    sources = {}
    for path, name in _groups([*inputs, *urls], output_root=output_root):
        sources.setdefault(path.resolve(), (path, name))
    if len({name for _, name in sources.values()}) == len(sources):
        return list(sources.values())

    # Paths from different input folders can have the same name relative to each folder.
    # Keep their directories relative to the common ancestor so reports can match both.
    parents = defaultdict(list)
    for resolved, (path, _) in sources.items():
        if path not in urls:
            parents[Path(resolved.anchor)].append(resolved.parent)
    bases = {anchor: Path(commonpath(paths)) for anchor, paths in parents.items()}
    prefixes = {anchor: Path(f"input_root_{i}") if len(bases) > 1 else Path()
                for i, anchor in enumerate(sorted(bases), 1)}
    names = {resolved: prefixes[Path(resolved.anchor)] / resolved.relative_to(bases[Path(resolved.anchor)])
             for resolved, (path, _) in sources.items() if path not in urls}
    top_level = {Path(name.parts[0]) for name in names.values()}
    remote_root = Path("remote")
    for i in range(1, len(top_level) + 2):
        if remote_root not in top_level:
            break
        remote_root = Path(f"remote_{i}")
    return [(path, names[resolved] if resolved in names else remote_root / name)
            for resolved, (path, name) in sources.items()]


def _json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with _stage(path) as pending:
        pending.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


@contextmanager
def _stage(target):
    with TemporaryDirectory(prefix=".birefnet-staging-", dir=target.parent) as staging:
        pending = Path(staging) / target.name
        yield pending
        pending.replace(target)


def _remote_image(url, directory, index):
    import requests
    from PIL import Image

    if urlsplit(url).scheme != "https":
        raise ValueError("Remote images must use HTTPS.")
    path = directory / f"remote_{index}.img"
    with requests.get(url, stream=True, timeout=(15, 45)) as response:
        response.raise_for_status()
        if urlsplit(response.url).scheme != "https":
            raise ValueError("Remote image redirected away from HTTPS.")
        size = 0
        with path.open("wb") as sink:
            for chunk in response.iter_content(1024 * 1024):
                size += len(chunk)
                if size > 64 * 1024 * 1024:
                    raise ValueError("Remote image exceeds 64 MiB.")
                sink.write(chunk)
    with Image.open(path) as uploaded:
        suffix = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp",
                  "BMP": ".bmp", "TIFF": ".tiff"}.get(uploaded.format)
        if not suffix:
            raise ValueError(f"Unsupported remote image format: {uploaded.format}")
    return path.rename(path.with_suffix(suffix))


def infer(args):
    urls = {}
    with TemporaryDirectory(prefix="birefnet-v2-") as folder:
        for i, url in enumerate(args.url, 1):
            path = _remote_image(url, Path(folder), i)
            urls[path] = url
        infer_media(args, urls)


def infer_media(args, urls):
    args.output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(args.output.resolve() / ".birefnet-inference.lock")):
        records = []
        try:
            _infer_media(args, urls, records)
        except (Exception, KeyboardInterrupt):
            if records:
                try:
                    report = _output(args.output, Path("inference_report.json"))
                    _json(report, {"status": "incomplete", "inputs": records})
                except OSError as error:
                    print(f"Cannot save the incomplete inference report: {error}", file=sys.stderr)
            raise


def _verify_mask_video(path, target, width, height, frame_count):
    import cv2

    encoded = cv2.VideoCapture(str(path))
    try:
        ok, first = encoded.read()
        frames = encoded.get(cv2.CAP_PROP_FRAME_COUNT)
        if (not ok or first.shape[:2] != (height, width)
                or (isfinite(frames) and frames > 0 and int(frames) != frame_count)):
            raise OSError(f"The video writer did not encode the expected frames: {target}")
    finally:
        encoded.release()


def _write_mask_video(path, target, batch_size, predict, smoother=None):
    import cv2
    import numpy as np

    with _stage(target) as pending:
        capture = cv2.VideoCapture(str(path))
        try:
            if not capture.isOpened():
                raise OSError(f"Could not open {path}")
            metadata = [capture.get(prop) for prop in
                        (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT, cv2.CAP_PROP_FPS)]
            if not all(isfinite(value) and value > 0 for value in metadata):
                raise OSError(f"Missing video dimensions or frame rate: {path}")
            width, height, fps = int(metadata[0]), int(metadata[1]), metadata[2]
            if not width or not height:
                raise OSError(f"Invalid video dimensions: {path}")
            # MP4V needs even dimensions; extend the last row or column.
            out_w, out_h = width + width % 2, height + height % 2
            writer = cv2.VideoWriter(str(pending), cv2.VideoWriter_fourcc(*"mp4v"), fps, (out_w, out_h), False)
            frame_count, resized = 0, 0
            forward_time, max_memory = 0., 0
            try:
                if not writer.isOpened():
                    raise OSError(f"Could not open video output {target}")
                done = False
                while not done:
                    frames = []
                    for _ in range(batch_size):
                        ok, frame = capture.read()
                        if not ok:
                            done = True
                            break
                        if frame.shape[:2] != (height, width):
                            frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_LINEAR)
                            resized += 1
                        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                    if frames:
                        _, masks, report = predict(frames)
                        forward_time += report["forward_seconds"]
                        max_memory = max(max_memory, report["cuda_peak_allocated_bytes"] or 0)
                        for frame, mask in zip(frames, masks.numpy(), strict=True):
                            if mask.shape != (height, width):
                                raise ValueError(f"Expected a {width}x{height} video mask; received shape {mask.shape}.")
                            if smoother is not None:
                                mask = smoother.step(frame, mask)
                            pixels = np.pad((mask.clip(0, 1) * 255).astype(np.uint8),
                                            ((0, out_h-height), (0, out_w-width)), mode="edge")
                            writer.write(pixels)
                            frame_count += 1
            finally:
                writer.release()
            if not frame_count:
                raise OSError(f"Video contains no readable frames: {path}")
        finally:
            capture.release()
        _verify_mask_video(pending, target, out_w, out_h, frame_count)
    return {"frames": frame_count, "fps": fps, "resized_frames": resized,
            "source_size": [width, height], "output_size": [out_w, out_h],
            "forward_seconds": forward_time, "cuda_peak_allocated_bytes": max_memory}


def _infer_media(args, urls, records):
    import numpy as np
    from PIL import Image, ImageOps
    import torch

    pipeline = _module("inference")
    postprocess = _module("postprocess")
    options = pipeline.Options(profile=args.profile, width=args.width, height=args.height,
                               geometry=args.geometry, batch_size=args.batch_size,
                               oom=args.oom, augmentation=args.augmentation,
                               decoder_width=args.decoder_width, decoder_height=args.decoder_height,
                               native_limit=args.native_limit, compile_mode=args.compile_mode)
    if not 0 <= args.video_stabilize <= 1:
        raise ValueError("--video-stabilize must be between 0 and 1.")
    runner = pipeline.Runner(args.model, args.device, args.precision, "Keep loaded")
    start = perf_counter()
    images = []

    def pred(batch):
        tensor = torch.from_numpy(np.stack(batch)).float().div_(255)
        masks, report = runner.predict(tensor, options)
        return tensor, masks, report

    def flush():
        if not images:
            return
        inputs, names, frames = zip(*images)
        x, masks, report = pred(frames)
        batch_records = []
        for path, name, mask in zip(inputs, names, masks, strict=True):
            png = _output(args.output, name.with_suffix(".mask.png"))
            with _stage(png) as pending:
                Image.fromarray((mask.numpy() * 255).astype(np.uint8)).save(pending)
            record = {"input": urls.get(path, str(path)), "output": str(png),
                      "relative_input": name.as_posix(),
                      "relative_output": png.relative_to(args.output).as_posix()}
            batch_records.append(record)
            records.append(record)
        if args.rgba:
            radius = 90 if args.foreground or args.profile == "HF demo" else 0
            rgba = postprocess.cutout(x, masks, foreground_radius=radius)[0]
            for name, colors, record in zip(names, rgba, batch_records, strict=True):
                png = _output(args.output, name.with_suffix(".rgba.png"))
                scaled = colors.numpy() * 255
                pixels = scaled.round().astype(np.uint8)
                pixels[..., 3] = scaled[..., 3].astype(np.uint8)
                with _stage(png) as pending:
                    Image.fromarray(pixels).save(pending)
                record["rgba"] = str(png)
                record["relative_rgba"] = png.relative_to(args.output).as_posix()
        stats.append(report)
        images.clear()

    stats = []
    for path, name in _unique_inputs(args.inputs, urls, args.output.resolve()):
        if path.suffix.lower() in IMAGE_EXTS:
            with Image.open(path) as source:
                loaded = ImageOps.exif_transpose(source)
                frame = np.array(loaded.convert("RGBA" if "A" in loaded.getbands() or "transparency" in loaded.info else "RGB"))
            if images and images[0][2].shape != frame.shape:
                flush()
            images.append((path, name, frame))
            if len(images) == options.batch_size:
                flush()
            continue

        flush()
        target = _output(args.output, name.with_suffix(".mask.mp4"))
        smoother = postprocess.TemporalMasks(args.video_stabilize) if args.video_stabilize else None
        video = _write_mask_video(path, target, options.batch_size, pred, smoother)
        records.append({"input": str(path), "output": str(target),
                        "relative_input": name.as_posix(), "relative_output": target.relative_to(args.output).as_posix(),
                        **video})
    flush()
    if not records:
        raise ValueError("No usable input media.")
    summary = {"elapsed_seconds": perf_counter() - start, "inputs": records, "image_batches": stats,
               "model": str(args.model), "options": vars(options)}
    path = _output(args.output, Path("inference_report.json"))
    _json(path, summary)
    if args.zip:
        archive = _output(args.output, Path("birefnet_results.zip"))
        with _stage(archive) as pending, ZipFile(pending, "w") as bundle:
            bundle.write(path, path.relative_to(args.output))
            for record in records:
                for key in ("output", "rgba"):
                    if key in record:
                        artifact = Path(record[key])
                        bundle.write(artifact, artifact.relative_to(args.output))
        print(archive)
    print(path)


def _prediction_index(report, pred_root):
    records = json.loads(report.read_text(encoding="utf-8-sig"))["inputs"]
    predictions = {}
    stems = defaultdict(list)
    by_basename = None
    for record in records:
        if Path(record["output"]).suffix.casefold() != ".png":
            continue
        if "relative_input" in record and "relative_output" in record:
            key = Path(record["relative_input"])
            path = (pred_root / record["relative_output"]).resolve()
        else:
            original = Path(record["output"])
            path = original.resolve()
            # Older reports may point to a valid file or have been moved with their output directory.
            if not path.is_relative_to(pred_root) or not path.is_file():
                if by_basename is None:
                    by_basename = defaultdict(list)
                    for candidate in pred_root.rglob("*.png"):
                        if candidate.is_file():
                            by_basename[Path(candidate.name)].append(candidate.resolve())
                matches = by_basename[Path(original.name)]
                if len(matches) != 1:
                    raise ValueError(f"Cannot locate a unique output for {original} in {report}.")
                path = matches[0]
            if not path.is_relative_to(pred_root):
                raise ValueError(f"Reported mask is outside the prediction directory: {path}")
            key = path.relative_to(pred_root).with_name(Path(record["input"]).name)
        if not path.is_relative_to(pred_root):
            raise ValueError(f"Reported mask is outside the prediction directory: {path}")
        if key in predictions and predictions[key] != path:
            raise ValueError(f"More than one reported prediction matches {key}.")
        if key not in predictions:
            stems[key.with_suffix("")].append(path)
        predictions[key] = path
    return predictions, stems


def _reported_prediction(index, relative):
    predictions, stems = index
    if relative in predictions:
        return predictions[relative]
    matches = stems.get(relative.with_suffix(""), ())
    if len(matches) > 1:
        raise ValueError(f"Ambiguous reported masks for {relative}. Match the input filename including its extension.")
    return matches[0] if matches else None


def _find_prediction(pred_root, relative):
    base = pred_root / relative.with_suffix(".mask.png")
    prefix = base.stem + "_"
    versions = [path for path in base.parent.glob(escape(prefix) + "*.png")
                if path.stem[len(prefix):].isdigit()]
    if base.is_file():
        versions.append(base)
    if len(versions) > 1:
        raise ValueError(
            f"Multiple masks match {relative}. Select the inference run with --inference-report."
        )
    return versions[0] if versions else pred_root / relative.with_suffix(".png")


def _mask_pixels(image, size=None, *, prefer_alpha=False):
    import numpy as np
    from PIL import Image

    if image.mode.startswith("I;16") or (image.mode == "I" and image.format == "PNG"):
        pixels = np.asarray(image, dtype=np.float32) / 65535
    elif image.mode == "F":
        pixels = np.asarray(image, dtype=np.float32)
    else:
        grey = None
        if prefer_alpha and ("A" in image.getbands() or "transparency" in image.info):
            alpha = image.convert("RGBA").getchannel("A")
            if alpha.getextrema()[0] < 255:
                grey = alpha
        if grey is None:
            grey = image.convert("L")
        if size and size != grey.size:
            grey = grey.resize(size, Image.Resampling.BILINEAR)
        return np.asarray(grey, dtype=np.float32) / 255, False
    if not np.isfinite(pixels).all() or pixels.min() < 0 or pixels.max() > 1:
        raise ValueError("A high-precision mask must contain finite values in its supported range.")
    if size and size != image.size:
        pixels = np.asarray(Image.fromarray(pixels).resize(size, Image.Resampling.BILINEAR))
    return pixels, True


def evaluate(args):
    from PIL import Image

    metric = _module("metrics").Metrics(args.task)
    gt_paths = sorted(p for p in args.gt.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    pred_root = args.pred.resolve()
    predictions = _prediction_index(args.inference_report, pred_root) if args.inference_report else None
    missing = []
    for path in gt_paths:
        relative = path.relative_to(args.gt)
        predicted = (_find_prediction(pred_root, relative) if predictions is None
                     else _reported_prediction(predictions, relative))
        if predicted is None or not predicted.is_file():
            missing.append(str(relative))
            continue
        with Image.open(path) as truth, Image.open(predicted) as estimate:
            prefer_alpha = args.task == "Matting"
            gt, gt_high = _mask_pixels(truth, prefer_alpha=prefer_alpha)
            pred, pred_high = _mask_pixels(estimate, truth.size, prefer_alpha=prefer_alpha)
        metric.step(pred, gt, high_precision=gt_high or pred_high)
    if missing:
        raise FileNotFoundError(f"{len(missing)} missing prediction(s): {missing[:10]}")
    result = metric.result()
    if args.report:
        _json(args.report, result)
    print(json.dumps(result, indent=2, ensure_ascii=False))


def upstream(args):
    upstream_root = args.upstream.resolve()
    if not (upstream_root / args.entry).is_file():
        raise FileNotFoundError(f"Cannot locate {args.entry} in {upstream_root}")
    if args.entry == "train.py":
        cmd = [sys.executable, str(PLUGIN / "train_adapter.py"), str(upstream_root), *args.arguments]
        subprocess.run(cmd, check=True)
    else:
        cmd = [sys.executable, args.entry, *args.arguments]
        subprocess.run(cmd, cwd=upstream_root, check=True)


def benchmark(args):
    import torch
    from statistics import median

    pipeline = _module("inference")
    if args.runs < 1 or args.warmup < 0:
        raise ValueError("Benchmark requires at least one measured run and a non-negative warmup.")
    runner = pipeline.Runner(args.model, args.device, args.precision, "Keep loaded")
    generator = torch.Generator().manual_seed(0)
    samples = []
    for side in args.resolutions:
        settings = pipeline.Options(width=side, height=side, batch_size=args.batch_size, oom="Fail")
        image = torch.rand(args.batch_size, side, side, 3, generator=generator)
        runs = []
        for i in range(args.warmup + args.runs):
            _, data = runner.predict(image, settings)
            if i >= args.warmup:
                runs.append(data)
        durations = [r["elapsed_seconds"] for r in runs]
        forward = [r["forward_seconds"] for r in runs]
        samples.append({
            "resolution": side, "device": runs[-1]["device"], "precision": runs[-1]["precision"],
            "median_forward_s": median(forward), "median_end_to_end_s": median(durations),
            "forward_frames_per_second": args.batch_size * len(forward) / max(1e-8, sum(forward)),
            "peak_allocated_bytes": max((r["cuda_peak_allocated_bytes"] or 0) for r in runs) or None,
        })
    result = {"checkpoint": str(args.model), "batch_size": args.batch_size, "samples": samples}
    if args.report:
        _json(args.report, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    cmds = p.add_subparsers(required=True)
    i = cmds.add_parser("infer")
    i.add_argument("--model", required=True, type=Path)
    i.add_argument("--output", required=True, type=Path)
    i.add_argument("--profile", choices=("ComfyUI", "Author evaluation", "HF demo"), default="Author evaluation")
    i.add_argument("--width", default=1024, type=int)
    i.add_argument("--height", default=1024, type=int)
    i.add_argument("--decoder-width", default=0, type=int)
    i.add_argument("--decoder-height", default=0, type=int)
    i.add_argument("--geometry", choices=("Stretch", "Fit and pad", "Native aligned"), default="Stretch")
    i.add_argument("--native-limit", type=int, default=2048)
    i.add_argument("--batch-size", default=1, type=int)
    i.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    i.add_argument("--precision", choices=("auto", "FP32", "BF16 mixed", "BF16 direct", "BF16 weights"), default="auto")
    i.add_argument("--augmentation", choices=("Off", "Horizontal flip", "Multiscale"), default="Off")
    i.add_argument("--compile-mode", choices=("Off", "Inductor", "AOT eager"), default="Off")
    i.add_argument("--oom", choices=("Fail", "Reduce batch", "Reduce batch and size"), default="Reduce batch")
    i.add_argument("--video-stabilize", default=0., type=float)
    i.add_argument("--rgba", action="store_true")
    i.add_argument("--zip", action="store_true")
    i.add_argument("--url", action="append", default=[])
    i.add_argument("--foreground", action="store_true")
    i.add_argument("inputs", nargs="*")
    i.set_defaults(run=infer)
    m = cmds.add_parser("evaluate")
    m.add_argument("--gt", type=Path, required=True)
    m.add_argument("--pred", type=Path, required=True)
    m.add_argument("--task", choices=("DIS5K", "COD", "HRSOD", "Matting"), default="DIS5K")
    m.add_argument("--report", type=Path)
    m.add_argument("--inference-report", type=Path, help="Use the mask paths recorded by a specific inference run")
    m.set_defaults(run=evaluate)
    b = cmds.add_parser("benchmark")
    b.add_argument("--model", required=True, type=Path)
    b.add_argument("--resolutions", type=int, nargs="+", default=[512, 1024])
    b.add_argument("--runs", type=int, default=10)
    b.add_argument("--warmup", type=int, default=3)
    b.add_argument("--batch-size", type=int, default=1)
    b.add_argument("--device", default="auto")
    b.add_argument("--precision", default="auto")
    b.add_argument("--report", type=Path)
    b.set_defaults(run=benchmark)
    for command, entry in (("train", "train.py"), ("author-benchmark", "tools/bench_fps.py"),
                           ("rank", "tools/select_best_ckpt.py")):
        sub = cmds.add_parser(command, add_help=False)
        sub.add_argument("--upstream", type=Path, default=PLUGIN.parent / "upstream")
        sub.set_defaults(run=upstream, entry=entry)
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["infer"]:
        args = i.parse_intermixed_args(argv[1:])
    else:
        args, extra = p.parse_known_args(argv)
        args.arguments = extra
        if extra and args.run is not upstream:
            p.error(f"unrecognized arguments: {' '.join(extra)}")
    args.run(args)


if __name__ == "__main__":
    main()
