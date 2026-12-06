"""Focused regressions from the independent package and canvas audit."""
import hashlib
import importlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import warnings

import cv2
import numpy as np
from PIL import Image
import torch

PLUGIN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PLUGIN.parent))
cli = importlib.import_module(f"{PLUGIN.name}.cli")
downloads = importlib.import_module(f"{PLUGIN.name}.download_models")
metrics = importlib.import_module(f"{PLUGIN.name}.metrics")
postprocess = importlib.import_module(f"{PLUGIN.name}.postprocess")
refine = importlib.import_module(f"{PLUGIN.name}.refine")
inference = importlib.import_module(f"{PLUGIN.name}.inference")
training = importlib.import_module(f"{PLUGIN.name}.train_adapter")
weights = importlib.import_module(f"{PLUGIN.name}.weights")


class AuditRegressions(unittest.TestCase):
    def test_nested_output_excluded_only_from_recursive_scan(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = root / "nested"
            output.mkdir()
            source = root / "photo.png"
            explicit = output / "explicit.png"
            note = root / "inputs.txt"
            source.touch()
            explicit.touch()
            note.write_text("nested/explicit.png\n", encoding="utf-8")
            self.assertEqual(list(cli._groups([root], output_root=output)), [(source, Path(source.name))])
            self.assertEqual(list(cli._groups([note], output_root=output)), [(explicit, Path(explicit.name))])
            self.assertEqual(list(cli._groups([output], output_root=root)), [(explicit, Path(explicit.name))])

    def test_train_paths_relative_to_the_caller(self):
        args = type("Args", (), {
            "upstream": PLUGIN.parent / "upstream",
            "entry": "train.py",
            "arguments": ["--data-root", "relative-data"],
        })()
        with patch.object(subprocess, "run") as run:
            cli.upstream(args)
        self.assertEqual(run.call_args.args[0][-1], "relative-data")
        self.assertNotIn("cwd", run.call_args.kwargs)

    def test_same_directory_batch_does_not_reprocess_its_previous_outputs(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            names = ["photo.png", "intentional.mask.png", "photo.mask.png", "photo.rgba.png", "clip.mask.mp4"]
            for name in names:
                (root / name).touch()
            report = {"inputs": [
                {"input": "photo.png", "relative_output": "photo.mask.png", "relative_rgba": "photo.rgba.png"},
                {"input": "clip.mp4", "relative_output": "clip.mask.mp4"},
            ]}
            (root / "inference_report.json").write_text(json.dumps(report))
            batch = list(cli._groups([root], output_root=root))
            self.assertEqual({name.name for _, name in batch}, set(names[:2]))
            explicit = root / "photo.mask.png"
            self.assertEqual(list(cli._groups([explicit], output_root=root)), [(explicit, Path(explicit.name))])

    def test_evaluation_uses_the_selected_inference_run(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            old_mask = root / "photo.mask.png"
            new_mask = root / "photo.mask_1.png"
            old_mask.touch()
            new_mask.touch()
            with self.assertRaisesRegex(ValueError, "--inference-report"):
                cli._find_prediction(root, Path("photo.png"))
            report = root / "inference_report_1.json"
            report.write_text(json.dumps({"inputs": [{
                "input": "photo.jpg", "output": str(new_mask),
                "relative_input": "photo.jpg", "relative_output": new_mask.name,
            }]}), encoding="utf-8")
            index = cli._prediction_index(report, root)
            self.assertEqual(cli._reported_prediction(index, Path("photo.png")), new_mask)

    def test_report_disambiguates_extensions_and_old_subdirectory_paths(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            rows = []
            for subdir, source_name, result in (
                ("a", "photo.png", "photo.mask.png"), ("a", "photo.jpg", "photo.mask_1.png"),
                ("b", "photo.jpg", "photo.mask.png"),
            ):
                dest = root / subdir / result
                dest.parent.mkdir(exist_ok=True)
                dest.touch()
                rows.append({"input": str(root / subdir / source_name), "output": str(dest)})
            report = root / "inference_report.json"
            report.write_text(json.dumps({"inputs": rows}), encoding="utf-8")
            index = cli._prediction_index(report, root)
            self.assertEqual(cli._reported_prediction(index, Path("a/photo.png")), root / "a/photo.mask.png")
            self.assertEqual(cli._reported_prediction(index, Path("b/photo.png")), root / "b/photo.mask.png")
            with self.assertRaisesRegex(ValueError, "Ambiguous"):
                cli._reported_prediction(index, Path("a/photo.tiff"))

    def test_inference_names_disambiguate_multiple_input_directories(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            sources = [root / "a", root / "b"]
            for directory in sources:
                directory.mkdir()
                (directory / "photo.png").touch()
            inputs = cli._unique_inputs(sources, {}, root / "results")
            self.assertEqual([name.as_posix() for _, name in inputs], ["a/photo.png", "b/photo.png"])
            self.assertEqual(cli._unique_inputs(sources[:1], {}, root / "results")[0][1], Path("photo.png"))

    def test_cli_infer_accepts_options_between_inputs(self):
        with patch.object(cli, "infer") as infer:
            cli.main(["infer", "first.png", "--model", "weights.pth",
                      "--output", "results", "second.png", "--rgba"])
        args = infer.call_args.args[0]
        self.assertEqual(args.inputs, ["first.png", "second.png"])
        self.assertTrue(args.rgba)

    def test_matting_decodes_transparency_and_opaque_grayscale_masks(self):
        opacity = np.array([[0, 128, 255]], dtype=np.uint8)
        rgba = np.full((1, 3, 4), 255, dtype=np.uint8)
        rgba[..., 3] = opacity
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "alpha.png"
            Image.fromarray(rgba).save(path)
            with Image.open(path) as image:
                result, _ = cli._mask_pixels(image, prefer_alpha=True)
                self.assertEqual(cli._mask_pixels(image)[0].min(), 1)
            np.testing.assert_allclose(result, opacity / 255)
        rgba[..., :3] = opacity[..., None]
        rgba[..., 3] = 255
        result, _ = cli._mask_pixels(Image.fromarray(rgba), prefer_alpha=True)
        np.testing.assert_allclose(result, opacity / 255)

    def test_identical_float_mattes_have_zero_error(self):
        matte = torch.full((1, 8, 8), .5)
        result = metrics.evaluate_masks(matte, matte, "Matting")
        for name in ("mae", "sad", "mad", "matting_mse", "mad_t", "sad_t", "mse_t"):
            self.assertEqual(result[name], 0., name)

    def test_16_bit_png_alpha_is_preserved_across_matching(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "alpha.png"
            values = np.array([[0, 32768], [16384, 65535]], dtype=np.uint16)
            Image.fromarray(values).save(path)
            with Image.open(path) as mask:
                recovered, high = cli._mask_pixels(mask, (2, 2))
                resized, _ = cli._mask_pixels(mask, (3, 3))
            self.assertTrue(high)
            np.testing.assert_allclose(recovered, values.astype(np.float32) / 65535)
            self.assertAlmostEqual(float(resized[1, 1]), float(recovered.mean()))
            score = metrics.Metrics("Matting")
            slightly_different = recovered.copy()
            slightly_different[0, 1] += 1 / 65535
            score.step(slightly_different, recovered, high_precision=True)
            self.assertGreater(score.result()["mad"], 0)
            self.assertLess(score.result()["mad"], .001)

    def test_grouped_training_resolves_truth_and_reads_bom_tsv(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            group = root / "DIS5K" / "DIS-TR"
            (group / "im").mkdir(parents=True)
            (group / "gt").mkdir()
            image = group / "im" / "img.jpg"
            mask = group / "gt" / "img.png"
            image.touch()
            mask.touch()
            pairs = list(training._grouped_training_pairs(root, "DIS5K", "DIS-TR"))
            self.assertEqual(pairs, [("DIS5K/DIS-TR/im/img.jpg", "DIS5K/DIS-TR/gt/img.png")])
            listing = root / "pairs.tsv"
            listing.write_text("\t".join(pairs[0]) + "\n", encoding="utf-8-sig")
            self.assertEqual(list(training._normalized_pairs(root, listing)), [list(pairs[0])])
            mask.unlink()
            with self.assertRaisesRegex(ValueError, "ground-truth"):
                list(training._grouped_training_pairs(root, "DIS5K", "DIS-TR"))

    def test_legacy_torch_checkpoint_and_nested_weight_wrapper(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "legacy.pth"
            torch.save({"state_dict": {"module._orig_mod.test": torch.ones(2)}},
                       path, _use_new_zipfile_serialization=False)
            state = weights.read_checkpoint(path)
            self.assertTrue(torch.equal(state["test"], torch.ones(2)))

    def test_interrupted_stage_preserves_previous_output(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "clip.mask.mp4"
            target.write_bytes(b"previous")
            with self.assertRaises(InterruptedError):
                with cli._stage(target) as pending:
                    pending.write_bytes(b"unfinished")
                    raise InterruptedError
            self.assertEqual(target.read_bytes(), b"previous")
            self.assertEqual(list(root.iterdir()), [target])

    def test_video_rejects_wrong_mask_dimensions_before_publishing(self):
        with TemporaryDirectory() as tmp:
            source = Path(tmp) / "input.mp4"
            target = Path(tmp) / "mask.mp4"
            writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"mp4v"), 12, (14, 10))
            try:
                if not writer.isOpened():
                    self.skipTest("OpenCV MP4V encoder unavailable")
                writer.write(np.zeros((10, 14, 3), dtype=np.uint8))
            finally:
                writer.release()
            report = {"forward_seconds": 0, "cuda_peak_allocated_bytes": None}

            def wrong_shape(frames):
                return None, torch.zeros(len(frames), 9, 14), report

            with self.assertRaisesRegex(ValueError, "14x10 video mask"):
                cli._write_mask_video(source, target, 1, wrong_shape)
            self.assertEqual(list(Path(tmp).iterdir()), [source])

            def correct_shape(frames):
                return None, torch.ones(len(frames), 10, 14), report

            self.assertEqual(cli._write_mask_video(source, target, 1, correct_shape)["frames"], 1)
            self.assertTrue(target.is_file())

    def test_transparent_rgb_cannot_tint_retained_foreground(self):
        a = torch.full((1, 24, 24, 4), .5)
        a[..., 3] = 0
        a[:, 8:16, 8:16, 3] = 1
        b = a.clone()
        for source, color in ((a, [1., 0., 0.]), (b, [0., 0., 1.])):
            source[..., :3] = torch.where(source[..., 3:4] == 0, torch.tensor(color), source[..., :3])
        matte = torch.full(a.shape[:3], .5)
        left = postprocess.cutout(a, matte, guided_radius=3, foreground_radius=9)
        right = postprocess.cutout(b, matte, guided_radius=3, foreground_radius=9)
        self.assertTrue(torch.equal(left[3], right[3]))
        self.assertTrue(torch.equal(left[0][a[..., 3] > 0], right[0][b[..., 3] > 0]))

    def test_cancel_stops_before_checkpoint_load(self):
        runner = inference.Runner("unloaded.pth", device="cpu")
        interrupt = unittest.mock.Mock(side_effect=InterruptedError)
        with patch.object(inference, "build_model") as build, self.assertRaises(InterruptedError):
            runner.predict(torch.zeros(1, 2, 2, 3), interrupt=interrupt)
        build.assert_not_called()

    def test_unsupported_precision_stops_before_checkpoint_load(self):
        runner = inference.Runner("unloaded.pth", device="cpu", precision="BF16 mixed")
        with patch.object(inference, "build_model") as build, self.assertRaisesRegex(ValueError, "BF16"):
            runner.predict(torch.zeros(1, 2, 2, 3))
        build.assert_not_called()

    def test_bf16_check_selects_requested_cuda_device(self):
        runner = inference.Runner("unloaded.pth", precision="BF16 mixed")
        device = torch.device("cuda:1")
        with patch.object(torch.cuda, "device") as select, patch.object(
            torch.cuda, "is_bf16_supported", return_value=True,
        ) as supported:
            self.assertEqual(runner._precision(device), "BF16 mixed")
        select.assert_called_once_with(device)
        supported.assert_called_once_with(including_emulation=False)

    def test_matte_rejects_nonfinite_foreground_and_background(self):
        frame = torch.zeros(1, 3, 3, 4)
        mask = torch.zeros(1, 3, 3)
        invalid = torch.full_like(frame, float("nan"))
        with self.assertRaisesRegex(ValueError, "Image contains NaN"):
            postprocess.cutout(invalid, mask)
        with self.assertRaisesRegex(ValueError, "Background contains NaN"):
            postprocess.cutout(frame, mask, background=invalid)

    def test_bad_range_cleared_and_can_be_retried(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            entry = {"path": "weights.pth", "size": 4, "sha256": hashlib.sha256(b"good").hexdigest()}
            target = root / entry["path"]
            target.write_bytes(b"good")
            parts = downloads._parts(entry, root)
            parts[0].parent.mkdir()
            parts[0].write_bytes(b"fail")
            with self.assertRaisesRegex(OSError, "SHA-256 mismatch"):
                downloads._assemble(entry, root, parts)
            self.assertEqual(target.read_bytes(), b"good")
            self.assertFalse(parts[0].exists())
            parts[0].parent.mkdir()
            parts[0].write_bytes(b"good")
            self.assertEqual(downloads._assemble(entry, root, parts), target)
            self.assertEqual(target.read_bytes(), b"good")

    def test_7b_requires_a_full_digest(self):
        self.assertEqual(len(downloads.DRIVE["sha256"]), 64)

    def test_structural_metric_one_pixel_at_an_edge(self):
        for index in ((0, 0), (7, 7), (0, 7), (7, 0), (3, 2)):
            foreground = np.zeros((8, 8), dtype=np.float32)
            foreground[index] = 1
            score = metrics.Metrics("DIS5K")
            with warnings.catch_warnings():
                warnings.simplefilter("error", RuntimeWarning)
                score.step(foreground, foreground)
                result = score.result()
            self.assertAlmostEqual(result["s"], 1)
            self.assertEqual(result["iou_at_0.5"], 1)

    def test_e_measure_one_pixel_has_no_singular_denominator(self):
        for value in (0, 1):
            pixel = np.full((1, 1), value, dtype=np.float32)
            score = metrics.Metrics("HRSOD")
            score.step(pixel, pixel)
            self.assertAlmostEqual(score.result()["max_e"], 1)

    def test_zero_strength_skips_tile_inference(self):
        x = torch.rand((1, 8, 8, 3))
        seed = torch.full((1, 8, 8), .5)
        # A fractional mask would otherwise require inference.
        self.assertTrue(torch.equal(refine.refine_tiles(None, x, seed, strength=0), seed))

    def test_zero_strength_skips_optical_flow(self):
        source = np.zeros((8, 8, 3), dtype=np.uint8)
        mask = np.full((8, 8), .5, dtype=np.float32)
        state = postprocess.TemporalMasks(0)
        with patch.object(postprocess.cv2, "calcOpticalFlowFarneback") as flow:
            state.step(source, mask)
            self.assertTrue(np.array_equal(state.step(source, mask), mask))
            flow.assert_not_called()

    def test_scene_cut_detects_color_change_at_equal_luminance(self):
        red = np.full((24, 32, 3), (255, 0, 0), dtype=np.uint8)
        green = np.full_like(red, (0, 130, 0))
        mask = np.zeros((24, 32), dtype=np.float32)
        state = postprocess.TemporalMasks(.8, .24)
        state.step(red, 1 - mask)
        np.testing.assert_array_equal(state.step(green, mask), mask)

    def test_temporal_stabilization_ignores_invisible_colors(self):
        first = np.zeros((24, 32, 4), dtype=np.uint8)
        recolored = first.copy()
        recolored[..., :3] = 255
        mask = np.zeros((24, 32), dtype=np.float32)
        baseline = postprocess.TemporalMasks()
        baseline.step(first, 1 - mask)
        recolored_run = postprocess.TemporalMasks()
        recolored_run.step(recolored, 1 - mask)
        np.testing.assert_array_equal(baseline.step(first, mask), recolored_run.step(first, mask))


if __name__ == "__main__":
    unittest.main()
