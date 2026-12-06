"""Mask editing, foreground color estimation, and compositing."""
import re

import cv2
import numpy as np
import torch
import torch.nn.functional as F


def validate_image(image, label="Image"):
    if image.ndim != 4 or image.shape[-1] not in (1, 3, 4) or not image.numel():
        raise ValueError(f"{label} must be a nonempty BHWC image with 1, 3, or 4 channels.")
    if not torch.isfinite(image).all():
        raise ValueError(f"{label} contains NaN or infinity.")


def rgb_image(image):
    if image.shape[-1] == 1:
        return image.expand(-1, -1, -1, 3)
    return image[..., :3]


def estimate_foreground(image, alpha, kernel=90):
    if kernel < 1:
        raise ValueError("Foreground estimation kernel must be positive.")

    def estimate(src, foreground, background, a, radius):
        def blur(im):
            return cv2.blur(im, (radius, radius))

        af = blur(a)[..., None]
        a = a[..., None]
        fg = blur(foreground * a) / (af + 1e-5)
        bg = blur(background * (1 - a)) / (1 - af + 1e-5)
        return np.clip(fg + a * (src - a * fg - (1 - a) * bg), 0, 1), bg

    results = []
    for sample, mask in zip(image.detach().float().cpu().numpy(), alpha.detach().float().cpu().numpy(), strict=True):
        fg, bg = estimate(sample, sample, sample, mask, kernel)
        color, _ = estimate(sample, fg, bg, mask, 6)
        results.append(color)
    return torch.from_numpy(np.stack(results)).to(image.device)


def _guided(image, mask, radius):
    rgb = image.cpu().float().numpy()
    alpha = mask.cpu().float().numpy()
    length = radius * 2 + 1

    def blur(x):
        return cv2.boxFilter(x, -1, (length, length))

    result = []
    for frame, p in zip(rgb, alpha, strict=True):
        guide = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        mean_i, mean_p = blur(guide), blur(p)
        var = blur(guide * guide) - mean_i * mean_i
        cov = blur(guide * p) - mean_i * mean_p
        a = cov / (var + 1e-4)
        b = mean_p - a * mean_i
        corrected = np.clip(blur(a) * guide + blur(b), 0, 1)
        # Only update around the predicted edge, preserving confident interiors.
        uncertain = cv2.dilate((4 * p * (1 - p)).astype(np.float32), np.ones((5, 5), np.uint8))
        result.append(p * (1 - uncertain) + corrected * uncertain)
    return torch.from_numpy(np.stack(result)).to(mask.device)


def _morph(mask, offset):
    if not offset:
        return mask
    radius = abs(offset)
    x = mask[:, None] if offset > 0 else -mask[:, None]
    # Separable square kernel avoids a large unfolded tensor.
    x = F.max_pool2d(x, (1, radius * 2 + 1), stride=1, padding=(0, radius))
    x = F.max_pool2d(x, (radius * 2 + 1, 1), stride=1, padding=(radius, 0))[:, 0]
    return x if offset > 0 else -x


def _feather(mask, radius):
    if not radius:
        return mask
    sigma = max(radius / 2, 0.5)
    x = torch.arange(-radius, radius + 1, dtype=mask.dtype, device=mask.device)
    k = torch.exp(-0.5 * (x / sigma).square())
    k = k / k.sum()
    t = F.conv2d(F.pad(mask[:, None], (radius, radius, 0, 0), mode="replicate"), k.view(1, 1, 1, -1))
    return F.conv2d(F.pad(t, (0, 0, radius, radius), mode="replicate"), k.view(1, 1, -1, 1))[:, 0]


def match_mask(mask, image):
    if mask.ndim == 2:
        mask = mask[None]
    if mask.ndim != 3 or mask.shape[0] not in (1, len(image)) or not mask.numel():
        raise ValueError("Provide one mask or one mask per image.")
    mask = mask.to(device=image.device, dtype=torch.float32)
    if not torch.isfinite(mask).all():
        raise ValueError("Mask contains NaN or infinity.")
    if mask.shape[-2:] != image.shape[1:3]:
        mask = F.interpolate(mask[:, None], image.shape[1:3], mode="bilinear", align_corners=False)[:, 0]
    return mask.expand(len(image), -1, -1).clamp(0, 1)


def parse_color(text, like):
    if not re.fullmatch(r"#[0-9A-Fa-f]{6}", text):
        raise ValueError("Background color must be #RRGGBB.")
    return like.new_tensor([int(text[i:i+2], 16) / 255 for i in (1, 3, 5)])


@torch.inference_mode()
def cutout(image, mask, *, source_alpha="Multiply", input_mask="Foreground", mode="Soft",
           threshold=.5, offset=0, feather=0, guided_radius=0, foreground_radius=0,
           background=None, color="#FFFFFF"):
    validate_image(image)
    if background is not None:
        validate_image(background, "Background")
    image = image.float()
    rgb = rgb_image(image).clamp(0, 1)
    keep_alpha = source_alpha == "Multiply" and image.shape[-1] == 4
    source_coverage = image[..., 3].clamp(0, 1) if keep_alpha else None
    guidance = rgb
    if keep_alpha and (guided_radius or foreground_radius):
        # Fully transparent pixels have no defined color. Give spatial filters a stable background.
        guidance = torch.where(source_coverage[..., None] > 0, rgb, 1.)
    alpha = match_mask(mask, image)
    if input_mask == "Transparency":
        alpha = 1 - alpha
    if guided_radius:
        alpha = _guided(guidance, alpha, guided_radius)
    if mode == "Binary":
        alpha = (alpha >= threshold).float()
    alpha = _feather(_morph(alpha, offset), feather).clamp(0, 1)
    if keep_alpha:
        alpha = alpha * source_coverage
    fg = estimate_foreground(guidance, alpha, foreground_radius) if foreground_radius else rgb
    a = alpha[..., None]
    rgba = torch.cat((fg, a), dim=-1)
    if background is None:
        back = parse_color(color, fg)
    else:
        if len(background) not in (1, len(image)):
            raise ValueError("Background batch must contain one image or match the foreground batch.")
        back = rgb_image(background).to(fg).clamp(0, 1)
        if back.shape[1:3] != fg.shape[1:3]:
            back = F.interpolate(back.movedim(-1, 1), fg.shape[1:3], mode="bilinear", align_corners=False).movedim(1, -1)
    return rgba, alpha, 1 - alpha, a * fg + (1 - a) * back


class TemporalMasks:
    """Warp the previous mask to each incoming frame with backward optical flow."""

    def __init__(self, strength=.55, scene_cut=.24):
        self.strength = strength
        self.scene_cut = scene_cut
        self.gray = None
        self.color = None
        self.mask = None

    def step(self, image, mask):
        if self.strength == 0:
            return mask
        color = np.ascontiguousarray(image[..., :3])
        if image.shape[-1] == 4:
            alpha = image[..., 3:4].astype(np.float32) / 255
            color = np.rint(color * alpha + 255 * (1 - alpha)).astype(np.uint8)
        if color.shape[-1] == 1:
            gray = color[..., 0]
        else:
            gray = cv2.cvtColor(color, cv2.COLOR_RGB2GRAY)
        result = mask
        if self.color is not None and color.shape == self.color.shape:
            luma_delta = cv2.norm(gray, self.gray, cv2.NORM_L1) / gray.size
            color_delta = cv2.norm(color, self.color, cv2.NORM_L1) / color.size
            if max(luma_delta, color_delta) / 255 < self.scene_cut:
                flow = cv2.calcOpticalFlowFarneback(gray, self.gray, None, .5, 3, 15, 3, 5, 1.2, 0)
                h, w = mask.shape
                xx, yy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
                mapx, mapy = xx + flow[..., 0], yy + flow[..., 1]
                aligned = cv2.remap(self.mask, mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                previous = cv2.remap(self.gray, mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                diff = np.abs(gray.astype(np.float32) - previous.astype(np.float32)) / 255
                weight = self.strength * (1 - np.clip(diff / .35, 0, 1))
                result = mask * (1 - weight) + aligned * weight
        self.gray, self.color, self.mask = gray, color.copy(), result
        return result
