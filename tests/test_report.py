"""Report generation parity with upstream ``Clip3DForTextGeneration.generate``."""

import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import Protocol, cast

import mlx.core as mx
import numpy as np
import pytest
import torch
from medmlx_core.errors import ModelExecutionError
from medmlx_core.outputs import validate_outputs
from upstream_reference import (
    build_report_reference,
    randomize_batch_norm,
    save_batch_settings,
    write_report_tokenizer,
)

from merlin_mlx import load_report_generator, report
from merlin_mlx.bundle import Profile
from merlin_mlx.convert import convert_report
from merlin_mlx.report_generator import (
    MAX_NEW_TOKENS,
    REPETITION_PENALTY,
    SECTION_END,
    DecoderProfile,
    prompt,
)

ORGANS = ["liver", "kidneys"]


class _Decoder(Protocol):
    def batch_decode(self, sequences: torch.Tensor, **kwargs: object) -> list[str]: ...


def _upstream(
    reference: torch.nn.Module, volume: torch.Tensor, organ: str
) -> tuple[str, list[int]]:
    """The demo's generate call, with the tokens upstream decodes.

    The demo also passes a stopping criterion for token 48134, which lies outside
    RadLLaMA's 32,000-token vocabulary and never fires.
    """
    tokenizer = cast(_Decoder, vars(reference.get_submodule("decode_text"))["tokenizer"])
    decode = tokenizer.batch_decode
    captured: list[list[int]] = []

    def capture(sequences: torch.Tensor, **kwargs: object) -> list[str]:
        captured.extend(cast(list[list[int]], np.asarray(sequences).tolist()))
        return decode(sequences, **kwargs)

    vars(tokenizer)["batch_decode"] = capture
    generate = cast(Callable[..., list[str]], reference.generate)
    with torch.inference_mode():
        texts = generate(
            volume,
            [prompt(organ)],
            do_sample=False,
            num_beams=1,
            repetition_penalty=REPETITION_PENALTY,
            max_new_tokens=MAX_NEW_TOKENS,
        )
    del vars(tokenizer)["batch_decode"]
    return texts[0], captured[0]


@pytest.fixture(scope="module")
def seeded_report() -> tuple[torch.nn.Module, DecoderProfile]:
    """A narrow four-layer RadLLaMA with upstream's LoRA rank and a one-block-per-stage backbone."""
    torch.default_generator.manual_seed(43)
    profile = DecoderProfile(hidden=64, intermediate=128, layers=4, heads=4)
    reference = build_report_reference(profile, depths=(1, 1, 1, 1))
    randomize_batch_norm(reference)
    with torch.no_grad():
        for name, parameter in reference.named_parameters():
            if "lora_B" in name:  # peft starts B at zero; give the merge work to do
                parameter.normal_(0.0, 0.05)
            elif name.endswith("norm.weight"):
                parameter.uniform_(0.5, 1.5)
    return reference, profile


def test_seeded_report_bundle_and_runner_match_upstream(
    tmp_path: Path, seeded_report: tuple[torch.nn.Module, DecoderProfile]
) -> None:
    reference, profile = seeded_report
    source, bundle = tmp_path / "seeded.pt", tmp_path / "report"
    torch.save(reference.state_dict(), source)
    tokenizer = tmp_path / "tokenizer.json"
    write_report_tokenizer(tokenizer)
    convert_report(source, tokenizer, bundle, profile, "float32", Profile((1, 1, 1, 1)))
    volume = np.random.default_rng(7).standard_normal((1, 1, 64, 64, 64)).astype(np.float32)
    prepared = tmp_path / "volume.npy"
    np.save(prepared, volume)

    result = report.run(
        input_path=str(prepared),
        organ_systems=ORGANS,
        weights_path=str(bundle),
        output_dir=str(tmp_path / "a"),
    )
    validate_outputs(result)
    sections = cast(list[list[dict[str, object]]], result["details"]["reports"])[0]
    assert [section["organ_system"] for section in sections] == ORGANS
    generator = load_report_generator(bundle)
    ours = generator.generate(mx.array(volume), ORGANS)[0]
    for organ, mine, recorded in zip(ORGANS, ours, sections, strict=True):
        text, tokens = _upstream(reference, torch.tensor(volume), organ)
        assert mine.stop != "eos"  # upstream text would keep the end token
        assert list(mine.tokens) == tokens[: len(mine.tokens)]
        assert mine.text == text.split(SECTION_END)[0] == recorded["text"]
        assert recorded["tokens"] == len(mine.tokens) and recorded["stop"] == mine.stop
    written = Path(result["outputs"]["report"]).read_text()
    assert written == "\n".join(section.text.strip() for section in ours) + "\n"
    assert json.loads(Path(result["outputs"]["metadata"]).read_text()) == result["details"]

    # A cohort reuses one generator and reproduces the single call exactly.
    save_batch_settings(bundle / "tokenizer.json")
    with report.load_model(weights_path=str(bundle)) as model:
        again = model.run(
            input_path=str(prepared), organ_systems=ORGANS, output_dir=str(tmp_path / "b")
        )
    assert again["details"]["reports"] == result["details"]["reports"]


@pytest.mark.parametrize("defect", ["broadcast", "promotion"])
def test_converter_rejects_malformed_lora_before_merge(
    tmp_path: Path, seeded_report: tuple[torch.nn.Module, DecoderProfile], defect: str
) -> None:
    reference, profile = seeded_report
    state = reference.state_dict()
    name = next(k for k in state if k.endswith("q_proj.lora_A.default.weight"))
    if defect == "broadcast":
        state[name] = state[name][:, :1].clone()
    else:
        base = name.removesuffix("lora_A.default.weight") + "base_layer.weight"
        state[base] = state[base].half()
    source, bundle = tmp_path / "source.pt", tmp_path / "bundle"
    torch.save(state, source)
    tokenizer = tmp_path / "tokenizer.json"
    write_report_tokenizer(tokenizer)
    with pytest.raises(ValueError, match="q_proj"):
        convert_report(source, tokenizer, bundle, profile, "float32", Profile((1, 1, 1, 1)))
    assert not bundle.exists()


@pytest.mark.parametrize("overflow", ["adapter", "logits"])
def test_report_rejects_nonfinite_generation(
    tmp_path: Path, seeded_report: tuple[torch.nn.Module, DecoderProfile], overflow: str
) -> None:
    """Finite weights can overflow when projected to FP16 or scored in the decoder."""
    reference, profile = seeded_report
    state = reference.state_dict()
    if overflow == "adapter":
        state["adapter.linear2.bias"] = torch.full((profile.hidden,), 70000.0)
    else:
        name = next(k for k in state if k.endswith("model.norm.weight"))
        state[name] = torch.full((profile.hidden,), torch.finfo(torch.float32).max)
    source, bundle = tmp_path / "source.pt", tmp_path / "bundle"
    torch.save(state, source)
    tokenizer = tmp_path / "tokenizer.json"
    write_report_tokenizer(tokenizer)
    convert_report(source, tokenizer, bundle, profile, "float16", Profile((1, 1, 1, 1)))
    prepared = tmp_path / "volume.npy"
    np.save(prepared, np.zeros((1, 1, 32, 32, 16), np.float32))
    output = tmp_path / "report"
    with pytest.raises(ModelExecutionError, match="nonfinite"):
        report.run(
            input_path=str(prepared),
            organ_systems=["liver"],
            weights_path=str(bundle),
            output_dir=str(output),
        )
    assert not output.exists()


@pytest.mark.skipif(
    not all(
        os.environ.get(name)
        for name in ("MERLIN_REPORT_CHECKPOINT", "MERLIN_REPORT_BUNDLE", "MERLIN_REPORT_CT")
    ),
    reason="released report checkpoint, FP32 report bundle and CT not selected",
)
def test_released_report_bundle_matches_upstream_on_ct(tmp_path: Path) -> None:
    """The FP32 bundle against upstream with the released weights, for one section."""
    from merlin_mlx.prepare import prepare_volume

    sidecar = tmp_path / "ct.json"
    sidecar.write_text('{"Modality":"CT","IntensityUnits":"HU","SpatialUnits":"mm"}')
    volume, _ = prepare_volume(Path(os.environ["MERLIN_REPORT_CT"]), sidecar)
    generator = load_report_generator(os.environ["MERLIN_REPORT_BUNDLE"])
    assert generator.precision == "float32"
    (mine,) = generator.generate(mx.array(volume), ["liver"])[0]
    del generator
    mx.clear_cache()
    reference = build_report_reference()
    state = cast(
        dict[str, torch.Tensor],
        torch.load(
            os.environ["MERLIN_REPORT_CHECKPOINT"],
            map_location="cpu",
            mmap=True,
            weights_only=True,
        ),
    )
    reference.load_state_dict(state, strict=True, assign=True)
    text, tokens = _upstream(reference.eval(), torch.tensor(volume), "liver")
    assert list(mine.tokens) == tokens[: len(mine.tokens)]
    assert mine.text == text.split(SECTION_END)[0]


def test_eight_bit_report_matches_between_run_and_cohort(
    tmp_path: Path, seeded_report: tuple[torch.nn.Module, DecoderProfile]
) -> None:
    """quantize="8bit" packs every decoder projection on both paths, which then agree."""
    reference, profile = seeded_report
    source, bundle = tmp_path / "seeded.pt", tmp_path / "report"
    torch.save(reference.state_dict(), source)
    tokenizer = tmp_path / "tokenizer.json"
    write_report_tokenizer(tokenizer)
    convert_report(source, tokenizer, bundle, profile, "float16", Profile((1, 1, 1, 1)))
    volume = np.random.default_rng(7).standard_normal((1, 1, 64, 64, 64)).astype(np.float32)
    prepared = tmp_path / "volume.npy"
    np.save(prepared, volume)
    assert len(load_report_generator(bundle, quantize="8bit").quantized_weights) == 7 * 4

    result = report.run(
        input_path=str(prepared),
        organ_systems=ORGANS,
        weights_path=str(bundle),
        output_dir=str(tmp_path / "a"),
        quantize="8bit",
    )
    validate_outputs(result)
    assert result["details"]["quantize"] == "8bit"
    with report.load_model(weights_path=str(bundle), quantize="8bit") as model:
        again = model.run(
            input_path=str(prepared), organ_systems=ORGANS, output_dir=str(tmp_path / "b")
        )
    assert again["details"]["reports"] == result["details"]["reports"]
