"""Runner refusals; hermetic, no weights or reference checkout."""

import json
from dataclasses import asdict
from pathlib import Path
from typing import cast
from zipfile import ZipFile

import numpy as np
import pytest
from medmlx_core.errors import AssetNotReadyError, InvalidInputError
from medmlx_core.outputs import validate_outputs

from merlin_mlx import five_year, report, text
from merlin_mlx.bundle import FIVE_YEAR_COUNT, PHENOTYPE_COUNT
from merlin_mlx.medmlx import Selection, run


@pytest.mark.parametrize("bad_quantize", ["4bit", 8])
def test_report_rejects_unsupported_quantize_before_loading(
    tmp_path: Path, bad_quantize: object
) -> None:
    """Unsupported quantize values must raise InvalidInputError before touching weights."""
    bad = cast(report.Quantize, bad_quantize)
    with pytest.raises(InvalidInputError, match="quantize"):
        report.validate_arguments(
            image_path="ct.nii.gz",
            metadata_path="ct.json",
            output_dir=str(tmp_path / "out"),
            quantize=bad,
        )
    with pytest.raises(InvalidInputError, match="quantize"):
        report.run(
            image_path=str(tmp_path / "absent.nii.gz"),
            metadata_path=str(tmp_path / "absent.json"),
            output_dir=str(tmp_path / "out"),
            quantize=bad,
        )
    with pytest.raises(InvalidInputError, match="quantize"):
        report.load_model(weights_path=str(tmp_path / "absent"), quantize=bad)
    assert not (tmp_path / "out").exists()


def fake_bundle(folder: Path, classes: int = PHENOTYPE_COUNT) -> None:
    """A valid configuration beside unread weight files, for runners with a fake encoder."""
    folder.mkdir()
    config = {
        "format": "merlin-mlx-image-v1",
        "depths": [3, 8, 36, 3],
        "classes": classes,
        "dtype": "float32",
        "input_layout": "B1HWD",
    }
    (folder / "config.json").write_text(json.dumps(config))
    (folder / "model.safetensors").write_bytes(b"unused")
    (folder / "classifier.safetensors").write_bytes(b"unused")


@pytest.mark.parametrize(
    "shape, dtype_name, value",
    [
        ((1, 2, 2, 2, 2), "float32", 0.0),
        ((1, 1, 2, 2), "float32", 0.0),
        ((1, 1, 2, 2, 2), "float16", 0.0),
        ((1, 1, 2, 2, 2), "int32", 0.0),
        ((1, 1, 2, 2, 2), "float32", np.inf),
        ((1, 1, 2, 2, 2), "float32", np.nan),
        # HU that merlin_mlx.prepare has not scaled.
        ((1, 1, 2, 2, 2), "float32", -1000.0),
        ((1, 1, 2, 2, 2), "float32", 40.0),
    ],
)
def test_runner_rejects_invalid_tensor_shape_dtype_or_values(
    tmp_path: Path,
    shape: tuple[int, ...],
    dtype_name: str,
    value: float,
) -> None:
    """Refuse malformed, wrong-dtype, nonfinite, or unscaled HU tensors before loading weights."""
    source = tmp_path / "tensor.npy"
    arr = np.zeros(shape, dtype=np.dtype(dtype_name))
    arr.flat[0] = value
    np.save(source, arr, allow_pickle=False)
    weights = tmp_path / "weights"
    weights.mkdir()
    (weights / "config.json").write_text("{}")
    (weights / "model.safetensors").write_bytes(b"unused")
    with pytest.raises(InvalidInputError):
        run(
            image_path=str(source),
            weights_path=str(weights),
            output_dir=str(tmp_path / "out"),
        )


def test_run_writes_validated_outputs_and_metadata(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import mlx.core as mx

    import merlin_mlx
    from merlin_mlx.encoder import Encoding

    source = tmp_path / "input.npy"
    np.save(source, np.zeros((1, 1, 2, 2, 2), np.float32), allow_pickle=False)
    phenotypes, risk = tmp_path / "phenotypes", tmp_path / "five-year"
    fake_bundle(phenotypes)
    fake_bundle(risk, FIVE_YEAR_COUNT)

    class Encoder:
        def __init__(self, classes: int) -> None:
            self.classes = classes

        def encode(self, values: mx.array, *, include_spatial: bool) -> Encoding:
            return Encoding(
                pooled=values, spatial=(values,) if include_spatial else (),
                probabilities=mx.zeros((1, self.classes))
            )

    def load_encoder(path: str | Path, *, prepare_for_reuse: bool) -> Encoder:
        assert not prepare_for_reuse
        return Encoder(FIVE_YEAR_COUNT if Path(path) == risk else PHENOTYPE_COUNT)

    monkeypatch.setattr(merlin_mlx, "load_encoder", load_encoder)
    output = tmp_path / "out"
    output.mkdir()
    previous = tmp_path / "earlier.npz"
    previous.write_bytes(b"earlier scan")
    (output / "features.npz").symlink_to(previous)
    (output / "phenotypes.csv").symlink_to(tmp_path / "earlier.csv")
    result = run(
        image_path=str(source), weights_path=str(phenotypes), output_dir=str(output), overwrite=True
    )
    assert previous.read_bytes() == b"earlier scan"
    for role in ("features", "phenotypes"):
        assert result["details"][f"{role}_path"] == result["outputs"][role]
    _, artifacts = validate_outputs(result)
    assert {role: item["kind"] for role, item in artifacts.items()} == {
        "features": "feature_tensor",
        "phenotypes": "class_label",
        "metadata": "report",
    }
    assert (output / "features.npz").is_file()
    assert (output / "phenotypes.csv").is_file()
    assert json.loads((output / "features.json").read_text()) == result["details"]
    output = tmp_path / "risk"
    result = five_year.run(image_path=str(source), weights_path=str(risk), output_dir=str(output))
    _, artifacts = validate_outputs(result)
    assert {role: item["kind"] for role, item in artifacts.items()} == {
        "predictions": "class_label"
    }
    assert json.loads((output / "predictions.json").read_text()) == result["details"]
    # Each runner refuses the other model's bundle before reading its weights.
    with pytest.raises(AssetNotReadyError, match="6 outputs"):
        run(image_path=str(source), weights_path=str(risk), output_dir=str(tmp_path / "a"))
    with pytest.raises(AssetNotReadyError, match="1692 outputs"):
        five_year.run(
            image_path=str(source), weights_path=str(phenotypes), output_dir=str(tmp_path / "b")
        )


def test_cohort_matches_prepared_input_and_reuses_encoder(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise real preparation and serialization across mixed cases with one encoder."""
    import importlib
    from collections.abc import Callable

    import mlx.core as mx
    from numpy.typing import NDArray

    import merlin_mlx
    from merlin_mlx.encoder import Encoding
    from merlin_mlx.prepare import prepare

    nib = importlib.import_module("nibabel")
    create = cast(Callable[[NDArray[np.float32], NDArray[np.float64]], object], nib.Nifti1Image)
    save = cast(Callable[[object, Path], None], nib.save)
    volume = tmp_path / "input.nii.gz"
    save(create(np.zeros((4, 4, 4), np.float32), np.diag([1.5, 1.5, 3.0, 1.0])), volume)
    metadata = tmp_path / "ct.json"
    fields = {"Modality": "CT", "IntensityUnits": "HU", "SpatialUnits": "mm"}
    metadata.write_text(json.dumps({**fields, "free_text": "sensitive"}))
    bundle = tmp_path / "bundle"
    fake_bundle(bundle)
    loads: list[bool] = []

    class Encoder:
        def encode(self, values: mx.array, *, include_spatial: bool) -> Encoding:
            center = values[:, :, 112, 112, 80]
            return Encoding(
                pooled=center[None], spatial=(center,) * 4 if include_spatial else (),
                probabilities=mx.zeros((1, 1692))
            )

    def load_encoder(path: Path, *, prepare_for_reuse: bool) -> Encoder:
        assert path == bundle.resolve()
        loads.append(prepare_for_reuse)
        return Encoder()

    monkeypatch.setattr(merlin_mlx, "load_encoder", load_encoder)
    direct = merlin_mlx.run(
        image_path=str(volume),
        metadata_path=str(metadata),
        weights_path=str(bundle),
        output_dir=str(tmp_path / "direct"),
    )
    receipt = json.loads(Path(direct["outputs"]["metadata"]).read_text())
    assert receipt["preparation"]["source_metadata"] == fields
    assert receipt["input_shape"] == [1, 1, 224, 224, 160]
    assert "sensitive" not in json.dumps(direct)
    prepared = tmp_path / "prepared.npy"
    sidecar = prepare(volume, metadata_path=metadata, output_path=prepared)
    assert sidecar["source_name"] == volume.name
    assert sidecar["source_metadata"] == {**fields, "free_text": "sensitive"}
    with merlin_mlx.load_model(weights_path=str(bundle)) as model:
        with pytest.raises(InvalidInputError):
            model.run(
                image_path=str(volume),
                metadata_path=str(metadata),
                output_dir=str(tmp_path / "direct"),
            )
        assert loads == [False]
        first = model.run(
            image_path=str(volume),
            metadata_path=str(metadata),
            output_dir=str(tmp_path / "first"),
            output_selection="pooled",
        )
        second = model.run(image_path=str(prepared), output_dir=str(tmp_path / "second"))
        assert loads == [False, True]
        assert "preparation" not in second["details"]
        assert first["details"]["arrays"] == {"pooled": {"shape": [1, 1, 1], "layout": "1BC"}}
        with (
            np.load(first["outputs"]["features"]) as pooled,
            np.load(second["outputs"]["features"]) as full,
            np.load(direct["outputs"]["features"]) as baseline,
        ):
            assert pooled.files == ["pooled"]
            assert full.files == ["pooled", "stage.0", "stage.1", "stage.2", "stage.3"]
            np.testing.assert_array_equal(pooled["pooled"], np.array([[[0.5]]], np.float32))
            np.testing.assert_array_equal(pooled["pooled"], full["pooled"])
            for name in full.files:
                np.testing.assert_array_equal(full[name], baseline[name])
        (bundle / "config.json").write_text('{"changed":true}')
        with pytest.raises(AssetNotReadyError, match="changed"):
            model.run(image_path=str(prepared), output_dir=str(tmp_path / "changed"))
    model.close()
    with pytest.raises(RuntimeError, match="closed"):
        model.run(image_path=str(prepared), output_dir=str(tmp_path / "closed"))


def test_rejects_invalid_direct_arguments_before_weight_download(tmp_path: Path) -> None:
    source = tmp_path / "ct.nii"
    source.write_bytes(b"invalid")
    output = tmp_path / "out"
    metadata = tmp_path / "features.json"
    metadata.write_text("[]")
    with pytest.raises(InvalidInputError, match="metadata_path"):
        run(image_path=str(source), output_dir=str(output))
    with pytest.raises(InvalidInputError, match="metadata object"):
        run(image_path=str(source), output_dir=str(output), metadata_path=str(metadata))
    with pytest.raises(InvalidInputError, match="output_selection"):
        run(image_path=str(source), output_dir=str(output), output_selection=cast(Selection, "bad"))
    with pytest.raises(InvalidInputError, match="input"):
        run(
            image_path=str(source),
            output_dir=str(tmp_path),
            metadata_path=str(metadata),
            overwrite=True,
        )
    assert metadata.read_text() == "[]"
    metadata.write_text('{"Modality":"CT","IntensityUnits":"HU","SpatialUnits":"mm"}')
    with pytest.raises(InvalidInputError, match="NIfTI"):
        run(image_path=str(source), output_dir=str(output), metadata_path=str(metadata))
    prepared = tmp_path / "input.npy"
    np.save(prepared, np.zeros((1, 1, 4, 4, 4), np.float32))
    with pytest.raises(InvalidInputError, match="metadata_path"):
        run(image_path=str(prepared), output_dir=str(output), metadata_path=str(metadata))
    assert not output.exists()


def test_reject_concatenated_scan_tensors(tmp_path: Path) -> None:
    """The batch axis must carry all scans, including when a producer appends to a file."""
    source = tmp_path / "input.npy"
    with source.open("wb") as stream:
        for value in (0, 1):
            np.save(stream, np.full((1, 1, 4, 4, 4), value, np.float32), allow_pickle=False)
    with pytest.raises(InvalidInputError, match="one"):
        run(
            image_path=str(source),
            output_dir=str(tmp_path / "out"),
            weights_path=str(tmp_path / "absent"),
        )


@pytest.mark.parametrize("reuse", [False, True])
def test_overwrite_protects_linked_checkpoint(tmp_path: Path, reuse: bool) -> None:
    from merlin_mlx import load_model

    weights, output = tmp_path / "weights", tmp_path / "out"
    fake_bundle(weights)
    output.mkdir()
    config = weights / "config.json"
    target = config.rename(output / "features.json")
    config.symlink_to(target)
    original = target.read_bytes()
    source = tmp_path / "input.npy"
    np.save(source, np.zeros((1, 1, 4, 4, 4), np.float32), allow_pickle=False)
    with pytest.raises(InvalidInputError, match="weights"):
        if reuse:
            with load_model(weights_path=str(weights)) as model:
                model.run(image_path=str(source), output_dir=str(output), overwrite=True)
        else:
            run(
                image_path=str(source),
                weights_path=str(weights),
                output_dir=str(output),
                overwrite=True,
            )
    assert config.read_bytes() == original


def test_reject_damaged_archive_as_prepared_tensor(tmp_path: Path) -> None:
    source = tmp_path / "input.npy"
    source.write_bytes(b"PK\x03\x04broken")
    with pytest.raises(InvalidInputError, match="image_path"):
        run(
            image_path=str(source),
            output_dir=str(tmp_path / "out"),
            weights_path=str(tmp_path / "absent"),
        )


@pytest.mark.parametrize(
    "case",
    [
        "empty list",
        "non-string",
        "no words",
        "features suffix",
        "features shape",
        "truncated archive",
        "renamed array",
        "non-array member",
        "ambiguous pooled",
    ],
)
def test_text_refuses_before_loading(tmp_path: Path, case: str) -> None:
    """Refuse bad text or features before resolving weights or writing outputs."""
    value: object = {"empty list": [], "non-string": ["liver", 3], "no words": " \n"}.get(
        case, "liver"
    )
    features = None
    if case == "features suffix":
        features = tmp_path / "features.npy"
        np.save(features, np.zeros((1, 1, 2048), np.float32))
    elif case == "features shape":
        features = tmp_path / "features.npz"
        np.savez(features, pooled=np.zeros((1, 1, 512), np.float32))
    elif case == "truncated archive":
        features = tmp_path / "features.npz"
        np.savez(features, pooled=np.zeros((1, 1, 2048), np.float32))
        features.write_bytes(features.read_bytes()[:-12])
    elif case == "renamed array":
        features = tmp_path / "features.npz"
        with features.open("wb") as stream:
            np.save(stream, np.zeros((1, 1, 2048), np.float32))
    elif case == "non-array member":
        features = tmp_path / "features.npz"
        with ZipFile(features, "w") as archive:
            archive.writestr("pooled.npy", b"incomplete")
    elif case == "ambiguous pooled":
        features = tmp_path / "features.npz"
        with ZipFile(features, "w") as archive:
            for index, name in enumerate(("pooled.npy", "pooled")):
                with archive.open(name, "w") as stream:
                    np.save(stream, np.full((1, 1, 2048), index, np.float32))
    output = tmp_path / "out"
    with pytest.raises(InvalidInputError):
        text.run(
            text=cast(str, value),
            features_path=None if features is None else str(features),
            weights_path=str(tmp_path / "absent"),
            output_dir=str(output),
        )
    assert not output.exists()


@pytest.mark.parametrize("organ_systems", [[], ["brain"], ["liver", "liver"], "liver"])
def test_report_refuses_organ_systems_before_loading(tmp_path: Path, organ_systems: object) -> None:
    """Refuse an unknown, empty or repeated selection before reading the CT or the weights."""
    output = tmp_path / "out"
    with pytest.raises(InvalidInputError, match="organ_systems"):
        report.run(
            image_path=str(tmp_path / "absent.nii.gz"),
            organ_systems=cast(list[str], organ_systems),
            weights_path=str(tmp_path / "absent"),
            output_dir=str(output),
        )
    assert not output.exists()


def language_bundle(folder: Path, model: str) -> None:
    from merlin_mlx.report_generator import REPORT_FILES, REPORT_FORMAT, DecoderProfile
    from merlin_mlx.text_encoder import TEXT_FORMAT, TextProfile

    if model == "text":
        config = {"format": TEXT_FORMAT, "dtype": "float32", **asdict(TextProfile())}
        files = text.TEXT_FILES
    else:
        config = {
            "format": REPORT_FORMAT,
            "depths": [3, 8, 36, 3],
            "decoder_dtype": "float16",
            **asdict(DecoderProfile()),
        }
        files = REPORT_FILES
    folder.mkdir()
    for name in files:
        (folder / name).write_text(json.dumps(config) if name == "config.json" else "{")


@pytest.mark.parametrize("model", ["text", "report"])
def test_loaders_check_tokenizer_before_weights(tmp_path: Path, model: str) -> None:
    """A tokenizer can recognize the special tokens but lack the decoder vocabulary."""
    from merlin_mlx import load_report_generator, load_text_encoder

    folder = tmp_path / "bundle"
    language_bundle(folder, model)
    load = load_text_encoder if model == "text" else load_report_generator
    (folder / "tokenizer.json").write_text(
        '{"model":{"type":"WordLevel","vocab":{"<unk>":0,"<s>":1,"</s>":2},"unk_token":"<unk>"}}'
    )
    with pytest.raises(ValueError, match="vocabulary"):
        load(folder)


@pytest.mark.parametrize("model", ["text", "report"])
@pytest.mark.parametrize("defect", ["duplicate heads", "unreadable tokenizer"])
def test_malformed_language_bundle_is_an_asset_error(
    tmp_path: Path, model: str, defect: str
) -> None:
    weights = tmp_path / "bundle"
    language_bundle(weights, model)
    if defect == "duplicate heads":
        path = weights / "config.json"
        path.write_text('{"heads":6,' + path.read_text()[1:])
    output = tmp_path / "out"
    reason = "Duplicate" if defect == "duplicate heads" else "tokenizer.json"
    with pytest.raises(AssetNotReadyError, match=reason):
        if model == "text":
            text.run(text="liver", weights_path=str(weights), output_dir=str(output))
        else:
            source = tmp_path / "ct.npy"
            np.save(source, np.zeros((1, 1, 4, 4, 4), np.float32), allow_pickle=False)
            report.run(
                image_path=str(source), weights_path=str(weights), output_dir=str(output)
            )
    assert not output.exists()


@pytest.mark.parametrize("unknown, reason", [(7, "vocabulary"), (0, "prompt")])
def test_report_tokenizer_requires_dense_ids_and_a_start_token(
    tmp_path: Path, unknown: int, reason: str
) -> None:
    from merlin_mlx.report_generator import read_report_tokenizer

    vocab = {"<unk>": unknown, "<s>": 1, "</s>": 2}
    model = {"type": "WordLevel", "vocab": vocab, "unk_token": "<unk>"}
    path = tmp_path / "tokenizer.json"
    path.write_text(json.dumps({"model": model}))
    with pytest.raises(ValueError, match=reason):
        read_report_tokenizer(path, len(vocab))
