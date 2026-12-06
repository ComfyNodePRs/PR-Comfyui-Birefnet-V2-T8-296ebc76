"""Local checkpoint loading for both released layouts."""
import re
from pathlib import Path

import torch
from safetensors.torch import load_file

from .network.configuration_birefnet_v2 import BiRefNetV2Config
from .network.modeling_birefnet_v2 import BiRefNetV2

BACKBONES = {
    (384, 12): "dino_v3_s_plus",
    (768, 12): "dino_v3_b",
    (1024, 24): "dino_v3_l",
    (1280, 32): "dino_v3_h_plus",
    (4096, 40): "dino_v3_7b",
}
COMFY_OPTIONAL = re.compile(
    r"decoder\.(?:conv_ms_spvns\.[0-2]|or_module\.stages\.[0-2]\.gdt_convs_pred\.0)\.(?:weight|bias)"
)


def read_checkpoint(path):
    path = Path(path)
    if path.suffix.lower() == ".safetensors":
        raw = load_file(str(path))
    elif path.suffix.lower() == ".pth":
        with path.open("rb") as handle:
            can_mmap = handle.read(4) == b"PK\x03\x04"
        raw = torch.load(path, map_location="cpu", mmap=can_mmap, weights_only=True)
    else:
        raise ValueError(f"Unsupported BiRefNet V2 checkpoint extension: {path.suffix}")
    return normalize_checkpoint(raw)


def normalize_checkpoint(raw):
    if isinstance(raw, dict) and "state_dict" in raw:
        raw = raw["state_dict"]
    if not isinstance(raw, dict):
        raise ValueError("Expected a checkpoint state_dict.")
    state = {}
    for key, value in raw.items():
        if not isinstance(key, str) or not isinstance(value, torch.Tensor):
            raise ValueError(f"Invalid checkpoint entry {key!r}.")
        while key.startswith(("module.", "_orig_mod.")):
            key = key.split(".", 1)[1]
        if key in state:
            raise ValueError(f"Duplicate checkpoint key after stripping prefixes: {key}")
        state[key] = value
    return state


def detect(state):
    original = "decoder.pyramid_necks.0.conv.weight" in state
    repack = "decoder.pyramid_necks.0.weight" in state
    if original == repack:
        raise ValueError("Expected a BiRefNet V2 author or Comfy-Org checkpoint.")
    patch_key = "bb.model.patch_embed.proj.weight" if original else "bb.embeddings.patch_embeddings.weight"
    patch = state.get(patch_key)
    if patch is None or patch.ndim != 4 or patch.shape[1:] != (3, 16, 16):
        raise ValueError(f"Invalid BiRefNet V2 patch embedding: {patch_key}")
    exp = re.compile(r"bb\.model\.blocks\.(\d+)\." if original else r"bb\.layer\.(\d+)\.")
    blocks = {int(m[1]) for key in state if (m := exp.match(key))}
    backbone = BACKBONES.get((patch.shape[0], len(blocks)))
    if backbone is None or blocks != set(range(len(blocks))):
        raise ValueError(f"Unsupported DINOv3 width/block layout: {patch.shape[0]} / {len(blocks)}")
    return ("author" if original else "comfy"), backbone


def torch_key_to_comfy(key):
    """Map canonical decoder keys to the repack's flattened layout."""
    key = key.replace("squeeze_module.0.", "squeeze_module.")
    key = key.replace("decoder.or_module.stages.", "decoder.or_module.")
    key = key.replace(".gdt_convs_attn.0.", ".gdt_convs_attn.")
    key = key.replace("decoder.conv_out1.0.", "decoder.conv_out1.")
    key = re.sub(r"(decoder\.pyramid_necks\.\d+)\.conv\.", r"\1.", key)
    norm_wrappers = (
        r"(?:\.norm(?:_in|_out|1)?|\.boundary_branch\.[14]|\.shortcut\.1"
        r"|\.gate\.(?:q_proj|kv_proj)\.1|\.ipt_blk\.blocks\.[14]"
        r"|\.feat\.[14]|\.global_avg_pool\.2)\.1\.(?=weight$|bias$)"
    )
    return re.sub(norm_wrappers, lambda m: m[0][:-3] + ".", key)


def comfy_backbone_names(key):
    embedding = {
        "bb.model.cls_token": "bb.embeddings.cls_token",
        "bb.model.reg_token": "bb.embeddings.register_tokens",
        "bb.model.patch_embed.proj.weight": "bb.embeddings.patch_embeddings.weight",
        "bb.model.patch_embed.proj.bias": "bb.embeddings.patch_embeddings.bias",
    }
    if key in embedding:
        return (embedding[key],)
    block = re.fullmatch(r"bb\.model\.blocks\.(\d+)\.(.+)", key)
    if block is None:
        raise ValueError(f"Unsupported DINOv3 key for Comfy-Org format: {key}")
    prefix, suffix = f"bb.layer.{block[1]}.", block[2]
    if suffix == "attn.qkv.weight":
        return tuple(prefix + f"attention.{part}_proj.weight" for part in ("q", "k", "v"))
    replacements = {
        "attn.proj.": "attention.o_proj.",
        "gamma_1": "layer_scale1.lambda1",
        "gamma_2": "layer_scale2.lambda1",
        "mlp.fc1_g.": "mlp.gate_proj.",
        "mlp.fc1_x.": "mlp.up_proj.",
        "mlp.fc1.": "mlp.up_proj.",
        "mlp.fc2.": "mlp.down_proj.",
    }
    for old, new in replacements.items():
        if suffix.startswith(old):
            suffix = new + suffix[len(old):]
            break
    return (prefix + suffix,)


def checked_state(state, expected, layout):
    mapped = {}
    used = set()
    missing = []
    for key, target in expected.items():
        if layout == "comfy":
            if COMFY_OPTIONAL.fullmatch(key):
                mapped[key] = torch.zeros(target.shape, dtype=torch.float32)
                continue
            names = comfy_backbone_names(key) if key.startswith("bb.") else (torch_key_to_comfy(key),)
        else:
            names = (key,)
        if any(name not in state for name in names):
            missing.extend(name for name in names if name not in state)
            continue
        values = [state[name] for name in names]
        if not all(value.is_floating_point() for value in values):
            raise ValueError(f"Non-floating checkpoint tensor: {names}")
        value = values[0] if len(values) == 1 else torch.cat(values, dim=0)
        if value.shape != target.shape:
            raise ValueError(f"Wrong shape for {key}: {tuple(value.shape)} != {tuple(target.shape)}")
        if used.intersection(names):
            raise ValueError(f"Checkpoint key used more than once: {names}")
        used.update(names)
        mapped[key] = value
    unexpected = sorted(state.keys() - used)
    if missing or unexpected:
        raise ValueError(
            f"Checkpoint mismatch: {len(missing)} missing {missing[:12]}, "
            f"{len(unexpected)} unexpected {unexpected[:12]}"
        )
    return mapped


def build_model(path):
    state = read_checkpoint(path)
    layout, backbone = detect(state)
    with torch.device("meta"):
        network = BiRefNetV2(BiRefNetV2Config(bb=backbone))
    mapped = checked_state(state, network.state_dict(), layout)
    network.load_state_dict(mapped, strict=True, assign=True)
    # Drop the unused auxiliary heads after validating the exact checkpoint.
    network.decoder.conv_ms_spvns = None
    for stage in network.decoder.or_module.stages:
        stage.gdt_convs_pred = None
    for module in network.modules():
        for name, buf in tuple(module.named_buffers(recurse=False)):
            if buf.is_meta:
                if name not in module._non_persistent_buffers_set:
                    raise ValueError(f"Uninitialized checkpoint buffer: {name}")
                setattr(module, name, torch.empty(buf.shape, dtype=buf.dtype))
        if hasattr(module, "init_non_persistent_buffers"):
            module.init_non_persistent_buffers()
    return network.eval().requires_grad_(False), layout, backbone
