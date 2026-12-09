"""Shared configuration for inspection and training data loaders."""
from functools import partial
from pathlib import Path

import yaml
from torch.utils.data import DataLoader, Subset

from stage2_htr.augment import VALID_AUG_PROFILES

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs/stage2_data_synth100k.yaml"


def load_data_config(path=DEFAULT_CONFIG, *, project_root=PROJECT_ROOT):
    with open(path, encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    dataset = config["dataset"]
    loader = config["dataloader"]
    for name in ("image_height", "max_width"):
        value = dataset.get(name)
        if name == "max_width" and value is None:
            continue
        if type(value) is not int or value <= 0:
            raise ValueError(f"dataset.{name} must be a positive integer")
    for name, minimum in (("batch_size", 1), ("num_workers", 0)):
        value = loader[name]
        if type(value) is not int or value < minimum:
            raise ValueError(f"dataloader.{name} must be >= {minimum}")
    if type(dataset["invert_image"]) is not bool:
        raise ValueError("dataset.invert_image must be true or false")
    if type(dataset.get("augment", False)) is not bool:
        raise ValueError("dataset.augment must be true or false")
    if type(dataset.get("trust_manifest_dimensions", False)) is not bool:
        raise ValueError("dataset.trust_manifest_dimensions must be true or false")
    if type(dataset.get("descreen_halftone", False)) is not bool:
        raise ValueError("dataset.descreen_halftone must be true or false")
    aug_profile = dataset.get("aug_profile", "default")
    if aug_profile not in VALID_AUG_PROFILES:
        raise ValueError(f"dataset.aug_profile must be one of {VALID_AUG_PROFILES}")
    pad_horizontal = dataset.get("pad_horizontal", 0)
    if type(pad_horizontal) is not int or pad_horizontal < 0:
        raise ValueError("dataset.pad_horizontal must be a nonnegative integer")
    width_stride = dataset.get("width_stride", None)
    if width_stride is not None and (type(width_stride) is not int or width_stride <= 0):
        raise ValueError("dataset.width_stride must be null or a positive integer")
    if dataset.get("pixel_range", [0.0, 1.0]) != [0.0, 1.0]:
        raise ValueError("Only pixel_range [0.0, 1.0] is supported")
    config["paths"] = {
        key: str(Path(project_root) / value) for key, value in config["paths"].items()
    }
    return config


def dataset_options(config):
    settings = config["dataset"]
    opts = {key: settings[key] for key in
            ("image_height", "max_width", "augment", "invert_image")}
    if settings.get("pad_horizontal", 0):
        opts["pad_horizontal"] = settings["pad_horizontal"]
    if settings.get("width_stride") is not None:
        opts["width_stride"] = settings["width_stride"]
    if settings.get("trust_manifest_dimensions", False):
        opts["trust_manifest_dimensions"] = True
    if settings.get("descreen_halftone", False):
        opts["descreen_halftone"] = True
    aug_profile = settings.get("aug_profile", "default")
    if aug_profile != "default":
        opts["aug_profile"] = aug_profile
    return opts


def make_dataloader(dataset, config, **overrides):
    """Keep padding, worker settings, and pixel inversion in agreement."""
    from stage2_htr.collate import htr_collate_fn

    options = dict(config["dataloader"])
    options.update(overrides)
    pad_to_multiple = int(options.pop("pad_to_multiple", 1))
    underlying = dataset
    while isinstance(underlying, Subset):
        underlying = underlying.dataset
    invert = getattr(underlying, "invert_image", config["dataset"]["invert_image"])
    return DataLoader(
        dataset, collate_fn=partial(
            htr_collate_fn, pad_value=0.0 if invert else 1.0, pad_to_multiple=pad_to_multiple
        ), **options,
    )
