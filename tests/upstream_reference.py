"""Load the pinned I3ResNet definitions without the checkpoint-downloading factory."""

import importlib
import importlib.util
import os
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import cast

import pytest
from torch import nn


def build_reference(depths: tuple[int, ...]) -> nn.Module:
    selected = os.environ.get("MERLIN_REFERENCE")
    if selected is None:
        pytest.skip("Set MERLIN_REFERENCE to the pinned upstream checkout for graph parity")
    root = Path(selected) / "merlin"
    package = ModuleType("merlin")
    package.__path__ = [str(root)]
    models = ModuleType("merlin.models")
    models.__path__ = [str(root / "models")]
    # The original neural modules are executed unchanged. Their package factory
    # otherwise downloads ImageNet and Clinical-Longformer even for image-only use.
    sys.modules["merlin"] = package
    sys.modules["merlin.models"] = models
    modules: dict[str, ModuleType] = {}
    for name in ("inflate", "i3res"):
        spec = importlib.util.spec_from_file_location(
            f"merlin.models.{name}", root / "models" / f"{name}.py"
        )
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load pinned Merlin reference {name}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        modules[name] = module
    torchvision = importlib.import_module("torchvision.models.resnet")
    resnet = cast(Callable[..., nn.Module], torchvision.ResNet)
    i3resnet = cast(Callable[..., nn.Module], modules["i3res"].I3ResNet)
    reference = i3resnet(
        resnet(torchvision.Bottleneck, list(depths)),
        class_nb=1692,
        conv_class=True,
        ImageEmbedding=True,
    )
    return reference.eval()
