"""Explicit CPU-only .pt -> FP32 MLX bundle conversion.

Image bundles come from the released image-text checkpoint (image tower under
``encode_image.i3_resnet.``, 1,692 phenotype outputs) or the five-year prediction
checkpoint (a bare image-tower state dictionary, six disease outputs). They hold
the backbone in ``model.safetensors`` and the classifier in
``classifier.safetensors``. With ``--tokenizer``, the image-text checkpoint
instead becomes the text bundle: the Longformer report encoder in
``text.safetensors``, the text and image projections into the shared space in
``projection.safetensors`` and the given ``tokenizer.json``. The report-generation
checkpoint with ``--tokenizer`` becomes the report bundle: the FP32 image backbone
and adapter in ``image.safetensors``, RadLLaMA with its LoRA weights merged in four
decoder shards (FP16 unless ``--dtype float32``) and RadLLaMA's ``tokenizer.json``.
Source files are preserved, nothing is downloaded and no neural inference is run.
Install the ``convert`` extra and run
``python -m merlin_mlx.convert SOURCE --output BUNDLE [--tokenizer TOKENIZER] [--dtype DTYPE]``.
"""

from __future__ import annotations

import argparse
import importlib
import json
import shutil
from collections.abc import Callable, Mapping
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, cast

import numpy as np
from numpy.typing import NDArray

from merlin_mlx.bundle import DEFAULT_PROFILE, Profile, classifier_shapes, expected_shapes
from merlin_mlx.report_generator import (
    DECODER_FILES,
    DECODER_SHARDS,
    LORA_ALPHA,
    LORA_TARGETS,
    OUTPUT_TENSORS,
    REPORT_FORMAT,
    DecoderDtype,
    DecoderProfile,
    decoder_shapes,
    image_shapes,
    read_report_tokenizer,
)
from merlin_mlx.text_encoder import (
    TEXT_FORMAT,
    TextProfile,
    projection_shapes,
    read_tokenizer,
    text_shapes,
)

if TYPE_CHECKING:
    import torch

type Tensors = dict[str, NDArray[np.float32]]
type Writer = Callable[[Path], None]

IMAGE_PREFIX = "encode_image.i3_resnet."
TEXT_PREFIX = "encode_text.text_encoder."
DECODER_PREFIX = "decode_text.text_decoder.base_model.model."
# ModifiedI3ResNet keeps the I3ResNet stem and stages in an nn.Sequential.
FEATURES_PREFIX = "encode_image.vision_model.features."
FEATURES = {"0": "conv1", "1": "bn1", "4": "layer1", "5": "layer2", "6": "layer3", "7": "layer4"}


def _read_state(source: Path, destination: Path) -> dict[str, torch.Tensor]:
    import torch

    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Destination already exists: {destination}")
    loaded: object = torch.load(source, map_location="cpu", weights_only=True, mmap=True)
    if not isinstance(loaded, Mapping):
        raise ValueError("Expected a Merlin state dictionary")
    raw = cast(Mapping[object, object], loaded)
    state: dict[str, torch.Tensor] = {}
    for k, v in raw.items():
        if not isinstance(k, str) or not isinstance(v, torch.Tensor):
            raise ValueError(
                "Expected string keys and Torch tensors in the Merlin state dictionary"
            )
        state[k] = v
    return state


def _array(name: str, value: torch.Tensor, shape: tuple[int, ...]) -> NDArray[np.float32]:
    """Return a finite float32 copy, collapsing a 1x1x1 head convolution to a dense layer."""
    import torch

    if value.dtype != torch.float32:
        raise ValueError(f"Unsupported Merlin tensor dtype: {name}")
    array = value.detach().cpu().numpy()
    if len(shape) == 2 and array.shape[2:] == (1, 1, 1):
        array = array[:, :, 0, 0, 0]
    elif array.ndim == 5:
        array = array.transpose(0, 2, 3, 4, 1)
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError(f"Invalid Merlin tensor: {name}")
    if name.endswith(".running_var") and np.any(array < 0):
        raise ValueError(f"Negative BatchNorm variance: {name}")
    return np.ascontiguousarray(array)


def _require(found: Tensors, wanted: Mapping[str, tuple[int, ...]]) -> None:
    if found.keys() != wanted.keys():
        raise ValueError(f"Missing Merlin tensors: {sorted(wanted.keys() - found.keys())}")


def _numpy_file(tensors: Tensors) -> Writer:
    save_file = cast(
        Callable[[Tensors, Path], None],
        importlib.import_module("safetensors.numpy").save_file,
    )
    return lambda path: save_file(tensors, path)


def _copy(source: Path) -> Writer:
    def write(path: Path) -> None:
        shutil.copyfile(source, path)

    return write


def _write_bundle(
    destination: Path, files: Mapping[str, Writer], config: Mapping[str, object]
) -> None:
    """Stage every file beside the destination, then publish the folder in one rename."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".merlin-convert-", dir=destination.parent) as tmp:
        staged = Path(tmp) / "bundle"
        staged.mkdir()
        for name, write in files.items():
            write(staged / name)
        text = json.dumps(config, indent=2, allow_nan=False) + "\n"
        (staged / "config.json").write_text(text)
        staged.rename(destination)


def convert(source: Path, destination: Path, profile: Profile = DEFAULT_PROFILE) -> None:
    state = _read_state(source, destination)
    # Upstream loads the five-year checkpoint straight into the image tower.
    if any(name.startswith(IMAGE_PREFIX) for name in state):
        image = {
            k.removeprefix(IMAGE_PREFIX): v for k, v in state.items() if k.startswith(IMAGE_PREFIX)
        }
    else:
        image = state
    if "classifier.bias" not in image or image["classifier.bias"].ndim != 1:
        raise ValueError("Expected a Merlin image classifier bias")
    profile = replace(profile, classes=int(image["classifier.bias"].shape[0]))
    expected = expected_shapes(profile)
    head = classifier_shapes(profile)
    tensors: Tensors = {}
    classifier: Tensors = {}
    for key, value in image.items():
        if key.endswith("num_batches_tracked") or key.startswith("contrastive_head."):
            continue
        target, wanted = (classifier, head) if key in head else (tensors, expected)
        if key not in wanted:
            raise ValueError(f"Unsupported Merlin image tensor: {key}")
        target[key] = _array(key, value, wanted[key])
    _require(tensors, expected)
    _require(classifier, head)
    _write_bundle(
        destination,
        {
            "model.safetensors": _numpy_file(tensors),
            "classifier.safetensors": _numpy_file(classifier),
        },
        {
            "format": "merlin-mlx-image-v1",
            "depths": profile.depths,
            "classes": profile.classes,
            "dtype": "float32",
            "input_layout": "B1HWD",
            "source_name": source.name,
        },
    )


def convert_text(
    source: Path,
    tokenizer: Path,
    destination: Path,
    profile: TextProfile | None = None,
) -> None:
    """Convert the image-text checkpoint's report encoder and both shared-space projections.

    Longformer's global-attention projections and pooler are omitted: Merlin
    passes no global attention mask and reads the start token's final state.
    """
    profile = profile or TextProfile()
    state = _read_state(source, destination)
    read_tokenizer(tokenizer, profile.vocab)
    expected = text_shapes(profile)
    text: Tensors = {}
    for name, value in state.items():
        if not name.startswith(TEXT_PREFIX):
            continue
        key = name.removeprefix(TEXT_PREFIX)
        if key.startswith("pooler.") or "_global." in key or key == "embeddings.position_ids":
            continue
        if key not in expected:
            raise ValueError(f"Unsupported Merlin text tensor: {name}")
        text[key] = _array(name, value, expected[key])
    _require(text, expected)
    heads = projection_shapes(profile)
    sources = {
        "text.weight": "encode_text.linear_layer.weight",
        "text.bias": "encode_text.linear_layer.bias",
        "image.weight": IMAGE_PREFIX + "contrastive_head.weight",
        "image.bias": IMAGE_PREFIX + "contrastive_head.bias",
    }
    if missing := [name for name in sources.values() if name not in state]:
        raise ValueError(f"Missing Merlin tensors: {missing}")
    projection = {key: _array(name, state[name], heads[key]) for key, name in sources.items()}
    _write_bundle(
        destination,
        {
            "text.safetensors": _numpy_file(text),
            "projection.safetensors": _numpy_file(projection),
            "tokenizer.json": _copy(tokenizer),
        },
        {
            "format": TEXT_FORMAT,
            "dtype": "float32",
            "vocab": profile.vocab,
            "positions": profile.positions,
            "hidden": profile.hidden,
            "heads": profile.heads,
            "intermediate": profile.intermediate,
            "layers": profile.layers,
            "attention_window": profile.attention_window,
            "max_length": profile.max_length,
            "source_name": source.name,
        },
    )


def _decoder_source(key: str) -> str:
    """Checkpoint name of a decoder tensor, before any LoRA merge."""
    if key == "lm_head.weight":
        return DECODER_PREFIX + key
    for target in LORA_TARGETS:
        if key.endswith(f".{target}.weight"):
            return DECODER_PREFIX + "model." + key.removesuffix("weight") + "base_layer.weight"
    return DECODER_PREFIX + "model." + key


def convert_report(
    source: Path,
    tokenizer: Path,
    destination: Path,
    profile: DecoderProfile | None = None,
    dtype: DecoderDtype = "float16",
    image: Profile = DEFAULT_PROFILE,
) -> None:
    """Convert the report-generation checkpoint: image backbone, adapter and RadLLaMA.

    LoRA updates are merged into the query and value weights in FP32, as peft's
    ``merge``: ``W + (B @ A) * alpha / r``. The final norm and output projection stay
    FP32 at either ``dtype``. Each decoder shard is built, written and
    released before the next, so conversion never holds the whole decoder twice.
    """
    import torch

    profile = profile or DecoderProfile()
    state = _read_state(source, destination)
    read_report_tokenizer(tokenizer, profile.vocab)
    wanted = image_shapes(image, profile)
    features: Tensors = {}
    for name, value in state.items():
        if not name.startswith(FEATURES_PREFIX) or name.endswith("num_batches_tracked"):
            continue
        index, rest = name.removeprefix(FEATURES_PREFIX).split(".", 1)
        key = f"{FEATURES.get(index, index)}.{rest}"
        if key not in wanted:
            raise ValueError(f"Unsupported Merlin image tensor: {name}")
        features[key] = _array(name, value, wanted[key])
    for part in ("weight", "bias"):
        name = f"adapter.linear2.{part}"
        if name not in state:
            raise ValueError(f"Missing Merlin tensors: {[name]}")
        features[f"adapter.{part}"] = _array(name, state[name], wanted[f"adapter.{part}"])
    _require(features, wanted)

    shards = [decoder_shapes(profile, shard) for shard in range(DECODER_SHARDS)]
    used = {_decoder_source(key) for shapes in shards for key in shapes}
    for key in [key for shapes in shards for key in shapes if key.split(".")[-2] in LORA_TARGETS]:
        stem = _decoder_source(key).removesuffix("base_layer.weight")
        used |= {f"{stem}lora_A.default.weight", f"{stem}lora_B.default.weight"}
    found = {name for name in state if name.startswith(DECODER_PREFIX)}
    if found != used:
        raise ValueError(
            f"Merlin decoder mismatch: missing={sorted(used - found)[:4]}, "
            f"unexpected={sorted(found - used)[:4]}"
        )

    def tensor(key: str, shape: tuple[int, ...]) -> torch.Tensor:
        name = _decoder_source(key)
        value = state[name]
        # Check each operand before broadcasting or dtype promotion can hide a mismatch.
        if value.dtype != torch.float32 or tuple(value.shape) != shape:
            raise ValueError(f"Invalid Merlin decoder tensor: {name}")
        if key.split(".")[-2] in LORA_TARGETS:
            stem = name.removesuffix("base_layer.weight")
            down, up = state[f"{stem}lora_A.default.weight"], state[f"{stem}lora_B.default.weight"]
            if (
                down.dtype != torch.float32
                or up.dtype != torch.float32
                or down.ndim != 2
                or down.shape[0] == 0
                or down.shape[1] != shape[1]
                or tuple(up.shape) != (shape[0], down.shape[0])
            ):
                raise ValueError(f"Invalid Merlin LoRA factors for {name}")
            value = value + (up @ down) * (LORA_ALPHA / down.shape[0])
        if dtype == "float16" and key not in OUTPUT_TENSORS:
            value = value.to(torch.float16)
        # Checked after the cast: FP16 overflows above 65,504.
        if not bool(torch.isfinite(value).all()):
            raise ValueError(f"Invalid Merlin decoder tensor: {name}")
        return value.contiguous()

    def shard_file(shapes: dict[str, tuple[int, ...]]) -> Writer:
        save_file = cast(
            Callable[[dict[str, torch.Tensor], Path], None],
            importlib.import_module("safetensors.torch").save_file,
        )
        return lambda path: save_file({k: tensor(k, v) for k, v in shapes.items()}, path)

    _write_bundle(
        destination,
        {"image.safetensors": _numpy_file(features)}
        | {name: shard_file(shapes) for name, shapes in zip(DECODER_FILES, shards, strict=True)}
        | {"tokenizer.json": _copy(tokenizer)},
        {
            "format": REPORT_FORMAT,
            "depths": image.depths,
            "input_layout": "B1HWD",
            "decoder_dtype": dtype,
            "vocab": profile.vocab,
            "hidden": profile.hidden,
            "intermediate": profile.intermediate,
            "layers": profile.layers,
            "heads": profile.heads,
            "rope_theta": profile.rope_theta,
            "rms_norm_eps": profile.rms_norm_eps,
            "source_name": source.name,
        },
    )


def _is_report(source: Path) -> bool:
    import torch

    state: object = torch.load(source, map_location="cpu", weights_only=True, mmap=True)
    if not isinstance(state, Mapping):
        return False
    keys = cast(Mapping[object, object], state).keys()
    return any(isinstance(key, str) and key.startswith(DECODER_PREFIX) for key in keys)


def main() -> None:
    """Convert one explicitly supplied local checkpoint without downloading assets."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--tokenizer",
        type=Path,
        help="Longformer or RadLLaMA tokenizer.json; writes the text or report bundle",
    )
    parser.add_argument(
        "--dtype", choices=("float16", "float32"), help="Report decoder precision (float16)"
    )
    args = parser.parse_args()
    report = args.tokenizer is not None and _is_report(args.source)
    if args.dtype is not None and not report:
        parser.error("--dtype applies only to the report-generation checkpoint")
    if args.tokenizer is None:
        convert(args.source, args.output)
    elif report:
        convert_report(args.source, args.tokenizer, args.output, dtype=args.dtype or "float16")
    else:
        convert_text(args.source, args.tokenizer, args.output)
    print(args.output.resolve())


if __name__ == "__main__":
    main()
