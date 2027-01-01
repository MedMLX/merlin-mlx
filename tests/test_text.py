"""Report encoder parity with upstream ``TextEncoder`` and the merlin-text runner."""

import importlib
import json
import os
import re
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import cast

import mlx.core as mx
import numpy as np
import pytest
import torch
from medmlx_core.errors import ModelExecutionError
from medmlx_core.outputs import validate_outputs
from medmlx_core.runtime import import_mlx
from numpy.typing import NDArray
from upstream_reference import build_text_reference, save_batch_settings

from merlin_mlx import load_text_encoder, text
from merlin_mlx.convert import convert_text
from merlin_mlx.text_encoder import TextEncoder, TextProfile, text_shapes
from merlin_mlx.text_encoder import Tokenizer as TextTokenizer

# The upstream demo report, a written HCC report, short prompts and two long
# reports: one past the 257-token attention reach, one past the 1,024-token limit.
DEMO = (
    "Lower thorax: A small low-attenuating fluid structure is noted in the right "
    "cardiophrenic angle in keeping with a tiny pericardial cyst.Liver and biliary tree: "
    "Normal. Gallbladder: Normal. Spleen: Normal. Pancreas: Normal. Adrenal glands: Normal. "
    "Kidneys and ureters: Symmetric enhancement and excretion of the bilateral kidneys, with "
    "no striated nephrogram to suggest pyelonephritis. Urothelial enhancement bilaterally, "
    "consistent with urinary tract infection. No renal/ureteral calculi. No hydronephrosis. "
    "Gastrointestinal tract: Normal. Normal gas-filled appendix. Peritoneal cavity: No free "
    "fluid. Bladder: Marked urothelial enhancement consistent with cystitis. Uterus and "
    "ovaries: Normal. Vasculature: Patent. Lymph nodes: Normal. Abdominal wall: Normal. "
    "Musculoskeletal: Degenerative change of the spine."
)
HCC = (
    "FINDINGS: Liver: Cirrhotic morphology with nodular contour and caudate lobe hypertrophy. "
    "A 4.2 x 3.8 cm arterially enhancing mass in segment VIII demonstrates washout on the "
    "portal venous phase with an enhancing capsule, LI-RADS 5. The main portal vein is patent. "
    "Spleen: Enlarged, measuring 15.1 cm. Moderate ascites. IMPRESSION: Cirrhosis with portal "
    "hypertension. Segment VIII observation compatible with hepatocellular carcinoma."
)
SECTIONS = (
    "Lower thorax: Bibasilar dependent atelectasis. No pleural effusion. Coronary artery "
    "calcifications. Liver: Hepatic steatosis. A 1.2 cm hypodense lesion in segment IVa is "
    "too small to characterize. Gallbladder: Cholelithiasis without pericholecystic fluid. "
    "Pancreas: Diffuse fatty atrophy. Adrenals: A 1.5 cm left adrenal adenoma. Kidneys: "
    "Bilateral simple cysts, the largest 3.1 cm. A 4 mm nonobstructing left renal calculus. "
    "Bowel: Sigmoid diverticulosis without diverticulitis. Vessels: Aortic atherosclerosis "
    "without aneurysm. Bones: Multilevel degenerative disc disease. Healed rib fractures. "
)
TEXTS = [DEMO, HCC, "Ascites", "Normal liver.", SECTIONS * 4, SECTIONS * 9]


def _tokenizer_file() -> Path:
    return Path(os.environ["MERLIN_TEXT_TOKENIZER"]) / "tokenizer.json"


def _reference(encoder: torch.nn.Module, texts: list[str]) -> tuple[NDArray[np.float64], list[int]]:
    """Upstream embeddings after MerlinArchitecture's normalization, and token counts."""
    sanitize = cast(
        Callable[[str], str], importlib.import_module("merlin.models.build").sanitize_report
    )
    tokenize = cast(Callable[..., Mapping[str, list[list[int]]]], vars(encoder)["tokenizer"])
    ids = tokenize([sanitize(item) for item in texts], truncation=True, max_length=1024)
    with torch.inference_mode():
        embeddings = cast(torch.Tensor, encoder(texts)).numpy().astype(np.float64)
    return _unit(embeddings), [len(item) for item in ids["input_ids"]]


def _unit(values: NDArray[np.float64]) -> NDArray[np.float64]:
    """MerlinArchitecture's ``x / x.norm(dim=-1, keepdim=True)``, in float64."""
    return values / np.linalg.norm(values, axis=-1, keepdims=True)


def _image_reference(
    pooled: NDArray[np.float32], weight: torch.Tensor, bias: torch.Tensor
) -> NDArray[np.float64]:
    """Upstream ``contrastive_head`` on the pooled grid, then the model's normalization."""
    features = torch.tensor(pooled)[:, :, None, None, None]
    projected = torch.nn.functional.conv3d(features, weight, bias).squeeze(3).squeeze(3).mean(2)
    return _unit(projected.numpy().astype(np.float64))


def test_seeded_text_bundle_and_runner_match_upstream(tmp_path: Path) -> None:
    """A two-layer Longformer with an 8-token window exercises the band mask on every text."""
    torch.default_generator.manual_seed(41)
    profile = TextProfile(layers=2, intermediate=256, attention_window=8)
    reference = build_text_reference(profile)
    with torch.no_grad():
        for name, parameter in reference.named_parameters():
            if "LayerNorm" in name and name.endswith("weight"):
                parameter.uniform_(0.5, 1.5)
            elif "LayerNorm" in name:
                parameter.uniform_(-0.1, 0.1)
    weight, bias = torch.randn(512, 2048, 1, 1, 1) * 0.02, torch.randn(512) * 0.02
    state = {f"encode_text.{k}": v for k, v in reference.state_dict().items()}
    state["encode_image.i3_resnet.contrastive_head.weight"] = weight
    state["encode_image.i3_resnet.contrastive_head.bias"] = bias
    source, bundle = tmp_path / "seeded.pt", tmp_path / "text"
    torch.save(state, source)
    convert_text(source, _tokenizer_file(), bundle, profile)
    pooled = np.random.default_rng(5).standard_normal((1, 2, 2048)).astype(np.float32)
    features = tmp_path / "features.npz"
    np.savez(features, pooled=pooled)

    result = text.run(
        text=TEXTS,
        features_path=str(features),
        weights_path=str(bundle),
        output_dir=str(tmp_path / "a"),
    )
    validate_outputs(result)
    expected, tokens = _reference(reference, TEXTS)
    image = _image_reference(pooled[0], weight, bias)
    details = result["details"]
    assert details["tokens"] == tokens and tokens[-1] == 1024
    assert details["truncated"] == [False] * 5 + [True]
    with np.load(result["outputs"]["embeddings"], allow_pickle=False) as saved:
        assert set(saved.files) == {"text", "image", "similarity"}
        np.testing.assert_allclose(saved["text"], expected, rtol=2e-4, atol=2e-5)
        np.testing.assert_allclose(saved["image"], image, rtol=2e-4, atol=2e-5)
        np.testing.assert_allclose(saved["similarity"], image @ expected.T, rtol=2e-4, atol=2e-5)
        np.testing.assert_array_equal(
            np.array(details["similarity"], np.float32), saved["similarity"]
        )
        first = {name: saved[name] for name in saved.files}
    assert json.loads(Path(result["outputs"]["metadata"]).read_text()) == details

    # A cohort reuses one encoder and reproduces the single call exactly.
    save_batch_settings(bundle / "tokenizer.json")
    with text.load_model(weights_path=str(bundle)) as model:
        output = tmp_path / "b"
        output.mkdir()
        (output / "text_embeddings.npz").symlink_to(tmp_path / "earlier.npz")
        again = model.run(
            text=TEXTS, features_path=str(features), output_dir=str(output), overwrite=True
        )
        assert again["details"]["embeddings_path"] == again["outputs"]["embeddings"]
        # Finite features can still overflow the FP32 norm and yield false zero scores.
        np.savez(features, pooled=np.full_like(pooled, 1e20))
        with pytest.raises(ModelExecutionError, match="norm"):
            model.run(text="Ascites", features_path=str(features), output_dir=str(tmp_path / "bad"))
        assert not (tmp_path / "bad").exists()
    with np.load(again["outputs"]["embeddings"], allow_pickle=False) as saved:
        assert saved.files == list(first)
        for name in saved.files:
            np.testing.assert_array_equal(saved[name], first[name])


def test_long_report_memory_does_not_grow_with_depth() -> None:
    """Upstream's 12 layers must not hold every layer's buffers for a 1,024-token report."""
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel

    evaluate = import_mlx().eval
    peaks: list[int] = []
    for layers in (2, 12):
        profile = TextProfile(layers=layers)
        # Every layer shares the first layer's arrays, so depth adds no weights.
        shared: dict[str, mx.array] = {}
        weights: dict[str, mx.array] = {}
        for name, shape in text_shapes(profile).items():
            key = re.sub(r"layer\.\d+", "layer.0", name)
            weights[name] = shared.setdefault(key, mx.full(shape, 1e-3))
        evaluate(shared)
        tokenizer = cast(TextTokenizer, Tokenizer(WordLevel({"<unk>": 0}, unk_token="<unk>")))
        encoder = TextEncoder(weights, profile, tokenizer)
        before = mx.get_active_memory()
        mx.reset_peak_memory()
        evaluate(encoder.hidden_states([0] * profile.max_length))
        peaks.append(mx.get_peak_memory() - before)
    assert peaks[1] < 1.5 * peaks[0]


@pytest.mark.skipif(
    not (os.environ.get("MERLIN_CHECKPOINT") and os.environ.get("MERLIN_TEXT_BUNDLE")),
    reason="released checkpoint and converted text bundle not selected",
)
def test_released_text_bundle_matches_upstream_on_reports() -> None:
    """The shipped bundle, tokenizer included, against upstream with the released weights."""
    reference = build_text_reference(TextProfile())
    state = cast(
        dict[str, torch.Tensor],
        torch.load(
            os.environ["MERLIN_CHECKPOINT"], map_location="cpu", mmap=True, weights_only=True
        ),
    )
    reference.load_state_dict(
        {
            k.removeprefix("encode_text."): v
            for k, v in state.items()
            if k.startswith("encode_text.")
        },
        strict=True,
    )
    expected, tokens = _reference(reference, TEXTS)
    encoding = load_text_encoder(os.environ["MERLIN_TEXT_BUNDLE"]).encode(TEXTS)
    assert list(encoding.tokens) == tokens
    assert tokens[-2] > 257 and encoding.truncated == (False,) * 5 + (True,)
    actual = np.asarray(encoding.embeddings, dtype=np.float64)
    np.testing.assert_allclose(actual, expected, rtol=2e-4, atol=2e-5)
