"""Run the pinned author training project with explicit data and configuration overrides."""
import argparse
from contextlib import nullcontext
from functools import partial
from importlib import import_module
from importlib.util import find_spec
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch


_TASK_DATA = {
    "DIS5K": ("DIS-TR", "DIS-VD,DIS-TE1,DIS-TE2,DIS-TE3,DIS-TE4"),
    "COD": ("TR-COD10K+TR-CAMO", "CHAMELEON,NC4K,TE-CAMO,TE-COD10K"),
    "HRSOD": ("TR-HRSOD+TR-UHRSD", "DAVIS-S,TE-HRSOD,TE-UHRSD,DUT-OMRON,TE-DUTS"),
    "General": (None, "DIS-VD,TE-P3M-500-NP"),
    "General-2K": (None, "DIS-VD,TE-P3M-500-NP"),
    "Matting": ("TR-P3M-10K", "TE-P3M-500-P,TE-P3M-500-NP"),
    "PolypSeg": ("TR-PolypSeg", "TE-Kvasir,TE-CVC-ClinicDB,TE-CVC-ColonDB,TE-CVC-300,TE-ETIS"),
}


def _apply_training_settings(config, values, data_root):
    from configs.config import ConfigData, ConfigLoss, ConfigMisc, ConfigTrain

    task = values.get("task", config.task)
    task_changed = task != config.task
    config.task = task
    root = data_root if data_root is not None else values.get("data_root_dir", config.data_root_dir)
    config.data_root_dir = str(Path(root).resolve())
    config.batch_size = values.get("batch_size", config.batch_size)
    config.global_batch_size = values.get("global_batch_size", config.global_batch_size)
    if task_changed:
        data_groups, testsets = _TASK_DATA.get(task, (None, ""))
        config.testsets = values.get("testsets", testsets)
        if data_groups is None:
            excluded = set(config.testsets.split(","))
            task_root = Path(config.data_root_dir) / task
            data_groups = "+".join(path.name for path in sorted(task_root.glob("*"))
                                   if path.name not in excluded and (path / "im").is_dir() and (path / "gt").is_dir())
        config.training_set = data_groups
        vars(config).update(vars(ConfigLoss(config)))
        if task in _TASK_DATA:
            vars(config).update(vars(ConfigMisc(config)))
    if task_changed or "batch_size" in values:
        vars(config).update(vars(ConfigData(config)))
    if "global_batch_size" in values:
        vars(config).update(vars(ConfigTrain(config)))
    vars(config).update(values)
    config.data_root_dir = str(Path(root).resolve())
    if "size" in values:
        config.size = tuple(config.size)
        config.ir_size = tuple(values.get("ir_size", config.size))
        config.or_size = tuple(values.get("or_size", config.ir_size))


def _grouped_training_pairs(root, task, datasets):
    extensions = {".png": 0, ".jpg": 1, ".jpeg": 2}
    for name in datasets.split("+"):
        source = root / task / name
        images, truth = source / "im", source / "gt"
        if not images.is_dir() or not truth.is_dir():
            raise ValueError(f"Training group needs both im/ and gt/: {source}")
        # Preserve the author's preference for PNG labels when several formats exist.
        labels = {}
        for path in sorted(truth.iterdir(), key=lambda p: (extensions.get(p.suffix.lower(), 3), p.name)):
            if path.is_file() and path.suffix.lower() in extensions:
                labels.setdefault(path.with_suffix(""), path)
        for path in sorted(images.iterdir()):
            if path.is_file() and path.suffix.lower() in extensions:
                label = labels.get(truth / path.stem)
                if label is None:
                    raise ValueError(f"No matching ground-truth mask for {path}")
                yield path.relative_to(root).as_posix(), label.relative_to(root).as_posix()


def _normalized_pairs(root, list_path):
    with Path(list_path).open(encoding="utf-8-sig") as source:
        for number, line in enumerate(source, 1):
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            pair = line.rstrip("\r\n").split("\t")
            if len(pair) != 2 or not all((root / path).is_file() for path in pair):
                raise ValueError(f"Invalid image and mask pair at {list_path}:{number}")
            yield pair


def _initialize_worker(worker_id, settings, previous):
    from configs.config import config

    vars(config).update(settings)
    if previous is not None:
        previous(worker_id)


def _install_training_loaders(config):
    import torch
    from engine import data as train_data, dynamic_sampler

    original_fixed = train_data.prepare_dataloader
    original_dynamic = dynamic_sampler.prepare_dynamic_dataloader
    worker_settings = {name: getattr(config, name) for name in (
        "dynamic_size", "background_color_synthesis", "data_aug_bg_replace_prob", "preproc_methods", "jitter_params",
    )}

    def configure_worker(loader):
        if not len(loader):
            raise ValueError("Training would produce no complete batches. Lower batch_size or add more training pairs.")
        if loader.num_workers:
            loader.worker_init_fn = partial(_initialize_worker, settings=worker_settings,
                                            previous=loader.worker_init_fn)
        return loader

    def fixed_loader(dataset, batch_size, is_train=True):
        if config.num_workers == 0:
            loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=is_train,
                                                 drop_last=True, pin_memory=torch.cuda.is_available())
            return configure_worker(loader)
        return configure_worker(original_fixed(dataset, batch_size, is_train))

    def dynamic_loader(dataset, batch_size, num_processes):
        spec = config.dynamic_size
        if spec["num_workers"]:
            return configure_worker(original_dynamic(dataset, batch_size, num_processes))
        sampler = dynamic_sampler.DynamicSizeBatchSampler(
            torch.utils.data.RandomSampler(dataset), batch_size, num_processes,
            spec=spec, seed=config.rand_seed, epoch_st=config.epoch_st,
        )
        loader = torch.utils.data.DataLoader(dataset, batch_sampler=sampler, pin_memory=torch.cuda.is_available())
        return configure_worker(loader)

    train_data.prepare_dataloader = fixed_loader
    dynamic_sampler.prepare_dynamic_dataloader = dynamic_loader


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("upstream", type=Path)
    p.add_argument("--config-json", type=Path, help="Object of named overrides for the upstream Config instance")
    p.add_argument("--data-root", type=Path, help="Directory containing upstream task/dataset/im and gt")
    p.add_argument("--train-list", type=Path, help="Pairs separated by tabs and relative to --data-root")
    p.add_argument("--epochs", type=int, required=True)
    p.add_argument("--ckpt_dir", type=Path, required=True)
    p.add_argument("--finetune", type=Path)
    args = p.parse_args()
    sys.path.insert(0, str(args.upstream.resolve()))
    from configs.config import config
    from models.backbones.dino_v3 import vit_model_to_out_indices

    values = {}
    if args.config_json:
        values = json.loads(args.config_json.read_text(encoding="utf-8-sig"))
        if not isinstance(values, dict):
            p.error("--config-json must contain an object.")
        unknown = set(values) - set(vars(config))
        if unknown:
            p.error(f"Unknown upstream settings: {sorted(unknown)}")
    _apply_training_settings(config, values, args.data_root)
    for size in (config.size, config.ir_size, config.or_size):
        if len(size) != 2 or any(side <= 0 or side % 32 for side in size):
            p.error("Upstream network sizes must be width and height divisible by 32.")
    config.max_size = tuple(max(d) for d in zip(config.size, config.ir_size, config.or_size, strict=True))
    if config.dynamic_size is not None and (config.load_all or config.rand_seed is None):
        p.error("Dynamic training requires load_all=false and a random seed.")
    if config.dynamic_size is not None and not tuple(config.size) == tuple(config.ir_size) == tuple(config.or_size):
        p.error("Dynamic training requires size, ir_size, and or_size to match.")
    if args.train_list:
        config.train_list = str(args.train_list.resolve())
    if not Path(config.data_root_dir).is_dir():
        p.error(f"Missing dataset directory: {config.data_root_dir}")
    if args.train_list and not args.train_list.is_file():
        p.error(f"Missing train pair list: {args.train_list}")

    if args.finetune:
        if not args.finetune.is_file() or args.finetune.suffix.lower() != ".pth":
            p.error("--finetune requires an original .pth checkpoint.")
        loader = import_module(f"{Path(__file__).resolve().parent.name}.weights")
        layout, bb = loader.detect(loader.read_checkpoint(args.finetune))
        if layout != "author":
            p.error("--finetune requires an original training checkpoint.")
        config.bb = bb
        from engine import model_optim
        model_optim.check_state_dict = loader.normalize_checkpoint
    package = Path(__file__).resolve().parent.name
    cfg_mod = import_module(f"{package}.network.configuration_birefnet_v2")
    model_mod = import_module(f"{package}.network.modeling_birefnet_v2")
    if config.bb in cfg_mod.DINO_V3_LATERAL_CHANNELS:
        config.lateral_channels_in_collection = cfg_mod.DINO_V3_LATERAL_CHANNELS[config.bb]
        indices = vit_model_to_out_indices[model_mod.DINO_V3_TIMM_MODELS[config.bb][0]]
        stages = config.unfreeze_bb_last_stages
        if not 0 <= stages <= len(indices):
            p.error(f"unfreeze_bb_last_stages must be between 0 and {len(indices)}.")
        config.unfreeze_bb_last_n = indices[-1] - (indices[-1-stages] if stages < len(indices) else -1)
    if args.epochs < 1:
        p.error("--epochs must be positive.")
    _install_training_loaders(config)
    sys.argv = ["train.py", "--epochs", str(args.epochs), "--ckpt_dir", str(args.ckpt_dir.resolve())]
    if args.finetune:
        sys.argv += ["--finetune", str(args.finetune.resolve())]
    from train import main as run

    optimizer_patch = nullcontext()
    if find_spec("triton") is None:
        if config.compile:
            config.compile = False
            print("Triton unavailable. Running the upstream training model in eager mode.", flush=True)
        if config.optimizer == "Lion":
            import lion_pytorch

            class EagerLion(lion_pytorch.Lion):
                def __init__(self, *args, **kwargs):
                    kwargs["use_triton"] = False
                    super().__init__(*args, **kwargs)

            optimizer_patch = patch.object(lion_pytorch, "Lion", EagerLion)
            print("Triton unavailable. Using the PyTorch Lion optimizer.", flush=True)
    root = Path(config.data_root_dir).resolve()
    pairs = (_normalized_pairs(root, config.train_list) if config.train_list
             else _grouped_training_pairs(root, config.task, config.training_set))
    with TemporaryDirectory(prefix="birefnet-pairs-") as folder, optimizer_patch:
        manifest = Path(folder) / "pairs.tsv"
        count = 0
        try:
            with manifest.open("w", encoding="utf-8") as output:
                for image, mask in pairs:
                    output.write(f"{image}\t{mask}\n")
                    count += 1
        except (OSError, ValueError) as error:
            p.error(str(error))
        if count == 0:
            p.error("No training image and mask pairs were found.")
        config.train_list = str(manifest)
        run()


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    main()
