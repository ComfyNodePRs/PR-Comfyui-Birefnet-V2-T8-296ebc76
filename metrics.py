"""Author metrics and direct calibration checks on foreground probabilities."""
import numpy as np
from skimage.morphology import skeletonize

from .network import author_metrics as m

_CLASSES = {
    "f": (m.FMeasure, "fm"), "wfm": (m.WeightedFMeasure, "wfm"),
    "s": (m.SMeasure, "sm"), "e": (m.EMeasure, "em"),
    "hce": (m.HCEMeasure, "hce"), "normalized_mae": (m.MAEMeasure, "mae"),
    "sad": (m.SADMeasure, "sad"), "matting_mse": (m.MattingMSEMeasure, "mse"),
    "mad": (m.MADMeasure, "mad"), "sad_t": (m.SADTMeasure, "sad_t"),
    "mse_t": (m.MSETMeasure, "mse_t"), "mad_t": (m.MADTMeasure, "mad_t"),
    "grad": (m.GRADMeasure, "grad"), "conn": (m.CONNMeasure, "conn"),
}
TASKS = {
    "DIS5K": ("f", "wfm", "normalized_mae", "s", "e", "hce"),
    "COD": ("s", "f", "wfm", "e", "normalized_mae"),
    "HRSOD": ("s", "f", "normalized_mae", "e"),
    "Matting": ("sad", "matting_mse", "mad", "sad_t", "mse_t", "mad_t", "grad", "conn", "s", "f"),
}
_ALPHA_MEASURES = {"sad", "matting_mse", "mad", "sad_t", "mse_t", "mad_t", "grad", "conn"}


class Metrics:
    def __init__(self, task):
        self.task = task
        self.measures = {name: _CLASSES[name][0]() for name in TASKS[task]}
        self.count = 0
        self.mae = 0.
        self.iou = 0.

    def step(self, pred, gt, *, high_precision=False):
        if pred.ndim != 2 or pred.shape != gt.shape or not pred.size:
            raise ValueError("Prediction and ground truth must be matching nonempty HW arrays.")
        if not np.isfinite(pred).all() or not np.isfinite(gt).all():
            raise ValueError("Cannot evaluate non-finite masks.")
        self.count += 1
        self.mae += float(np.abs(pred - gt).mean())
        pred_bin, gt_bin = pred >= .5, gt >= .5
        union = np.count_nonzero(pred_bin | gt_bin)
        self.iou += np.count_nonzero(pred_bin & gt_bin) / union if union else 1.
        scaled_pred = pred.clip(0, 1) * 255
        scaled_gt = gt.clip(0, 1) * 255
        pred = scaled_pred.astype(np.uint8)
        gt = np.rint(scaled_gt).astype(np.uint8)
        for name, metric in self.measures.items():
            if name == "hce":
                metric.step(pred, gt, skeletonize(gt > 128))
            elif high_precision and name in _ALPHA_MEASURES:
                metric.step(scaled_pred, scaled_gt)
            else:
                metric.step(pred, gt)

    def result(self):
        if not self.count:
            raise ValueError("No mask pairs to evaluate.")
        result = {"task": self.task, "count": self.count, "mae": self.mae / self.count,
                  "iou_at_0.5": self.iou / self.count}
        for name, metric in self.measures.items():
            scores = metric.get_results()[_CLASSES[name][1]]
            if isinstance(scores, dict):
                curve = scores["curve"]
                result[f"max_{name}"] = float(curve.max())
                result[f"mean_{name}"] = float(curve.mean())
                result[f"adaptive_{name}"] = float(scores["adp"])
            else:
                result[name] = float(scores)
        return result


def evaluate_masks(prediction, ground_truth, task):
    pred = prediction.detach().float().cpu().numpy()
    gt = ground_truth.detach().float().cpu().numpy()
    pred = pred[None] if pred.ndim == 2 else pred
    gt = gt[None] if gt.ndim == 2 else gt
    if pred.shape != gt.shape or pred.ndim != 3:
        raise ValueError("Prediction and ground truth must have identical BHW shapes.")
    acc = Metrics(task)
    for p, g in zip(pred, gt, strict=True):
        acc.step(p, g, high_precision=task == "Matting")
    return acc.result()
