"""Optional overlapping crops, fused at uncertain full-frame boundaries."""
import torch

from .inference import Options
from .postprocess import match_mask


def _steps(length, tile, overlap):
    if length <= tile:
        return [0]
    positions = list(range(0, length - tile + 1, tile - overlap))
    if positions[-1] != length - tile:
        positions.append(length - tile)
    return positions


@torch.inference_mode()
def refine_tiles(runner, image, coarse, tile=768, overlap=192, strength=.75,
                 resolution=768, interrupt=None, progress=None):
    if not 0 < overlap < tile:
        raise ValueError("Tile overlap must be smaller than the tile.")
    coarse = match_mask(coarse, image).cpu()
    if strength == 0:
        return coarse
    h, w = image.shape[1:3]
    ys, xs = _steps(h, tile, overlap), _steps(w, tile, overlap)
    crop_config = Options(width=resolution, height=resolution, geometry="Fit and pad")
    total, done = len(image) * len(ys) * len(xs), 0
    out = []
    for sample, seed in zip(image, coarse, strict=True):
        scores, counts = torch.zeros_like(seed), torch.zeros_like(seed)
        uncertain = (4 * seed * (1 - seed)).clamp(0, 1)
        for y in ys:
            for x in xs:
                if interrupt:
                    interrupt()
                y2, x2 = min(h, y+tile), min(w, x+tile)
                region = (slice(y, y2), slice(x, x2))
                if float(uncertain[region].max()) > .08:
                    crop = sample[None, y:y2, x:x2]
                    pred, _ = runner.predict(crop, crop_config, interrupt=interrupt)
                    wy = torch.hann_window(y2-y, periodic=False).clamp_min(.08)
                    wx = torch.hann_window(x2-x, periodic=False).clamp_min(.08)
                    weight = wy[:, None] * wx[None, :]
                    scores[region] += pred[0] * weight
                    counts[region] += weight
                done += 1
                if progress:
                    progress(done, total)
        local = torch.where(counts > 0, scores / counts.clamp_min(1e-8), seed)
        out.append(torch.lerp(seed, local, (uncertain * strength).clamp(0, 1)))
    return torch.stack(out)
