"""Load the pinned Merlin modules without the checkpoint-downloading factory.

``tools/qualify.py reference`` imports this module in an environment without the port.
"""

from __future__ import annotations

import importlib
import importlib.util
import os
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import TYPE_CHECKING, cast
from unittest.mock import MagicMock

import pytest
import torch
from torch import nn

if TYPE_CHECKING:
    from merlin_mlx.report_generator import DecoderProfile
    from merlin_mlx.text_encoder import TextProfile


def _upstream(*names: str) -> dict[str, ModuleType]:
    """Execute the named pinned ``merlin/models`` files unchanged, in order."""
    selected = os.environ.get("MERLIN_REFERENCE")
    if selected is None:
        pytest.skip("Set MERLIN_REFERENCE to the pinned upstream checkout for graph parity")
    root = Path(selected) / "merlin"
    package = ModuleType("merlin")
    package.__path__ = [str(root)]
    models = ModuleType("merlin.models")
    models.__path__ = [str(root / "models")]
    # The package factory would otherwise download ImageNet and Clinical-Longformer.
    sys.modules["merlin"] = package
    sys.modules["merlin.models"] = models
    modules: dict[str, ModuleType] = {}
    for name in names:
        spec = importlib.util.spec_from_file_location(
            f"merlin.models.{name}", root / "models" / f"{name}.py"
        )
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load pinned Merlin reference {name}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        modules[name] = module
    return modules


def build_text_reference(profile: TextProfile) -> nn.Module:
    """Build upstream ``TextEncoder`` unchanged around a local Longformer and tokenizer.

    ``MERLIN_TEXT_TOKENIZER`` names a folder holding the tokenizer files of
    yikuan8/Clinical-Longformer, which upstream loads by name. The Longformer has
    the profile's dimensions and fresh weights for the caller to replace.
    """
    folder = os.environ.get("MERLIN_TEXT_TOKENIZER")
    if folder is None:
        pytest.skip("Set MERLIN_TEXT_TOKENIZER to the Clinical-Longformer tokenizer folder")
    build = _upstream("inflate", "i3res", "build")["build"]
    transformers = importlib.import_module("transformers")
    config = transformers.LongformerConfig(
        vocab_size=profile.vocab,
        hidden_size=profile.hidden,
        num_hidden_layers=profile.layers,
        num_attention_heads=profile.heads,
        intermediate_size=profile.intermediate,
        max_position_embeddings=profile.positions,
        attention_window=[profile.attention_window] * profile.layers,
        type_vocab_size=1,
        layer_norm_eps=1e-5,
        hidden_act="gelu",
        pad_token_id=1,
        bos_token_id=0,
        eos_token_id=2,
        sep_token_id=2,
    )
    tokenizer: object = transformers.AutoTokenizer.from_pretrained(folder)

    def local_tokenizer(_name: str) -> object:
        return tokenizer

    def fresh_model(_name: str) -> nn.Module:
        return cast(nn.Module, transformers.LongformerModel(config))

    # Replace only the names upstream's module resolves; transformers is untouched.
    vars(build).update(
        AutoTokenizer=SimpleNamespace(from_pretrained=local_tokenizer),
        AutoModel=SimpleNamespace(from_pretrained=fresh_model),
    )
    return cast(nn.Module, build.TextEncoder()).eval()


def _report_folder() -> Path:
    folder = os.environ.get("MERLIN_REPORT_TOKENIZER")
    if folder is None:
        pytest.skip("Set MERLIN_REPORT_TOKENIZER to the RadLLaMA-7b tokenizer and config folder")
    return Path(folder)


def report_tokenizer() -> object:
    """RadLLaMA's own CheXagentTokenizer, which upstream loads by name with remote code.

    Its plotting and URL imports serve image tags, which reports never use, so
    placeholders stand in for those packages while the file loads.
    """
    path = _report_folder() / "tokenization_chexagent.py"
    spec = importlib.util.spec_from_file_location("tokenization_chexagent", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load RadLLaMA's tokenizer from {path}")
    module = importlib.util.module_from_spec(spec)
    backends = ("matplotlib.backends", "matplotlib.backends.backend_agg")
    plotting = ("matplotlib", "matplotlib.colors", "matplotlib.figure", *backends)
    absent = [name for name in (*plotting, "requests") if name not in sys.modules]
    sys.modules.update({name: MagicMock() for name in absent})
    try:
        spec.loader.exec_module(module)
    finally:
        for name in absent:
            del sys.modules[name]
    chexagent = cast(Callable[..., object], module.CheXagentTokenizer)
    return chexagent(
        vocab_file=str(path.with_name("tokenizer.model")),
        legacy=False,
        add_bos_token=True,
        add_eos_token=False,
        pad_token="<unk>",
    )


def save_batch_settings(path: Path) -> None:
    """Simulate a tokenizer saved after another task padded and truncated its batches."""
    tokenizer = importlib.import_module("tokenizers").Tokenizer.from_file(str(path))
    tokenizer.enable_padding(length=64)
    tokenizer.enable_truncation(max_length=5)
    tokenizer.save(str(path))


def write_report_tokenizer(destination: Path) -> None:
    """Write the ``tokenizer.json`` the report bundle ships, converted from ``tokenizer.model``.

    Merges are ranked by SentencePiece score. transformers 5 ranks them by token
    ID when it converts the file itself, which splits repeated spaces differently.
    """
    transformers = importlib.import_module("transformers")
    utilities = importlib.import_module("transformers.tokenization_utils_base")
    source = importlib.import_module("sentencepiece").SentencePieceProcessor(
        model_file=str(_report_folder() / "tokenizer.model")
    )
    pieces = [cast(str, source.id_to_piece(index)) for index in range(source.get_piece_size())]
    vocab = {piece: index for index, piece in enumerate(pieces)}
    scores = {piece: cast(float, source.get_score(index)) for index, piece in enumerate(pieces)}
    fast = transformers.LlamaTokenizerFast(
        vocab=vocab,
        merges=utilities.generate_merges(vocab, scores),
        add_bos_token=True,
        add_eos_token=False,
        pad_token="<unk>",
        add_prefix_space=True,
    )
    fast.backend_tokenizer.model.unk_token = "<unk>"
    fast.backend_tokenizer.save(str(destination))


def build_report_reference(
    profile: DecoderProfile | None = None, depths: tuple[int, ...] = (3, 8, 36, 3)
) -> nn.Module:
    """Build upstream ``Clip3DForTextGeneration`` unchanged around local RadLLaMA parts.

    ``MERLIN_REPORT_TOKENIZER`` names a folder holding RadLLaMA-7b's
    ``tokenizer.model``, ``tokenization_chexagent.py``, ``config.json`` and
    ``generation_config.json``. Without a profile the decoder parameters are empty,
    for ``load_state_dict(..., assign=True)`` with the released checkpoint. A profile
    gives fresh weights of its size; the adapter then maps to the profile's width
    instead of 4,096. ``depths`` replaces ResNet-152's stage depths in the image
    backbone.
    """
    folder = _report_folder()
    rrg = _upstream("inflate", "i3res", "radiology_report_generation")[
        "radiology_report_generation"
    ]
    transformers = importlib.import_module("transformers")
    resnet = importlib.import_module("torchvision.models.resnet")
    if profile is None:
        config = transformers.LlamaConfig.from_pretrained(folder)
    else:
        config = transformers.LlamaConfig(
            vocab_size=profile.vocab,
            hidden_size=profile.hidden,
            intermediate_size=profile.intermediate,
            num_hidden_layers=profile.layers,
            num_attention_heads=profile.heads,
            num_key_value_heads=profile.heads,
            rms_norm_eps=profile.rms_norm_eps,
            rope_theta=profile.rope_theta,
            max_position_embeddings=4096,
            bos_token_id=1,
            eos_token_id=2,
            tie_word_embeddings=False,
        )
    generation = transformers.GenerationConfig.from_pretrained(folder)
    tokenizer = report_tokenizer()

    def local_tokenizer(*_args: object, **_kwargs: object) -> object:
        return tokenizer

    def local_model(*_args: object, **_kwargs: object) -> nn.Module:
        if profile is None:
            # Seven billion empty parameters; the checkpoint supplies them.
            with importlib.import_module("accelerate").init_empty_weights():
                model = cast(nn.Module, transformers.LlamaForCausalLM(config))
        else:
            model = cast(nn.Module, transformers.LlamaForCausalLM(config))
        vars(model)["generation_config"] = generation
        return model

    def resnet152(*, pretrained: bool) -> nn.Module:
        del pretrained  # the checkpoint replaces every ImageNet weight
        return cast(nn.Module, resnet.ResNet(resnet.Bottleneck, list(depths)))

    vars(rrg).update(
        AutoTokenizer=SimpleNamespace(from_pretrained=local_tokenizer),
        AutoModelForCausalLM=SimpleNamespace(from_pretrained=local_model),
        torchvision=SimpleNamespace(models=SimpleNamespace(resnet152=resnet152)),
    )
    model = cast(nn.Module, rrg.Clip3DForTextGeneration())
    if profile is not None:
        # Upstream fixes the adapter at 4,096 outputs, RadLLaMA's width.
        adapter = cast(Callable[[int, int], nn.Module], rrg.Adapter)
        model.adapter = adapter(2048, profile.hidden)
    return model.eval()


def randomize_batch_norm(reference: nn.Module) -> None:
    """Give every batch norm nontrivial statistics and affine terms."""
    with torch.no_grad():
        for module in reference.modules():
            if isinstance(module, (nn.BatchNorm2d, nn.BatchNorm3d)):
                assert module.running_mean is not None
                assert module.running_var is not None
                module.running_mean.uniform_(-0.2, 0.2)
                module.running_var.uniform_(0.5, 1.5)
                module.weight.uniform_(0.5, 1.5)
                module.bias.uniform_(-0.1, 0.1)


def build_reference(depths: tuple[int, ...], classes: int = 1692) -> nn.Module:
    """Build the pinned I3ResNet with the phenotype (1,692) or five-year (6) classifier."""
    modules = _upstream("inflate", "i3res")
    torchvision = importlib.import_module("torchvision.models.resnet")
    resnet = cast(Callable[..., nn.Module], torchvision.ResNet)
    i3resnet = cast(Callable[..., nn.Module], modules["i3res"].I3ResNet)
    tasks = {1692: "PhenotypeCls", 6: "FiveYearPred"}
    if classes not in tasks:
        raise ValueError(f"Merlin has no {classes}-output classifier")
    reference = i3resnet(
        resnet(torchvision.Bottleneck, list(depths)),
        class_nb=classes,
        conv_class=True,
        **{tasks[classes]: True},
    )
    return reference.eval()


def run_reference(reference: nn.Module, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the ImageEmbedding=True features and the classifier probabilities.

    One unchanged PhenotypeCls or FiveYearPred forward runs; the pooled features
    are its global average pool, reshaped exactly as the ImageEmbedding branch
    returns them.
    """
    captured: list[torch.Tensor] = []

    def capture(_module: object, _arguments: object, output: torch.Tensor) -> None:
        captured.append(output.squeeze(2).squeeze(2).squeeze(2).unsqueeze(0))

    handle = reference.get_submodule("avgpool").register_forward_hook(capture)
    try:
        probabilities = cast(torch.Tensor, reference(image))
    finally:
        handle.remove()
    return captured[0], probabilities
