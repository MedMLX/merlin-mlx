"""Merlin's report generator in MLX: image backbone, adapter and RadLLaMA decoder."""

from __future__ import annotations

import importlib
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Protocol, cast

from medmlx_core.errors import AssetNotReadyError, InvalidInputError, ModelExecutionError
from medmlx_core.runtime import import_mlx
from medmlx_core.weights import load_tensors

from merlin_mlx.bundle import Profile, expected_shapes, load_tokenizer_file, read_json_object
from merlin_mlx.encoder import ImageBackbone

if TYPE_CHECKING:
    from mlx.core import Dtype, array

REPORT_FORMAT = "merlin-mlx-report"
REPORT_MODEL_ID = "merlin-report"
BOS_ID = 1
EOS_ID = 2
IMAGE_FEATURES = 2048
# Upstream LoraConfig(lora_alpha=16, r=512) on the query and value projections.
LORA_ALPHA = 16
LORA_TARGETS = ("q_proj", "v_proj")
# Upstream report_generation_demo.py: greedy decoding, repetition penalty 1.2 and
# at most 128 new tokens per organ system. Text after the first "###" is discarded.
MAX_NEW_TOKENS = 128
REPETITION_PENALTY = 1.2
SECTION_END = "###"
DECODER_SHARDS = 4
DECODER_FILES = tuple(
    f"decoder-{index}-of-{DECODER_SHARDS}.safetensors" for index in range(1, DECODER_SHARDS + 1)
)
REPORT_FILES = ("config.json", "image.safetensors", *DECODER_FILES, "tokenizer.json")
# Opt-in round-to-nearest affine quantization of the decoder's linear weights.
# Uncalibrated 4-bit turned every HCC_063 section into German or unrelated text,
# so only 8-bit is offered.
QUANTIZE_GROUP_SIZE = 64
QUANTIZE_BITS: dict[str, int] = {"8bit": 8}

# The 13 organ systems of upstream report_generation_demo.py, in its order. Each
# section is generated from "Generate a radiology report for <system>###\n".
ORGAN_SYSTEMS = (
    "lower thorax",
    "liver",
    "gallbladder",
    "spleen",
    "pancreas",
    "adrenal glands",
    "kidneys",
    "bowel",
    "peritoneum",
    "pelvic",
    "circulatory",
    "lymph nodes",
    "musculoskeletal",
)

type DecoderDtype = Literal["float32", "float16"]
type Quantize = Literal["8bit"]
type Stop = Literal["section_end", "eos", "length"]


@dataclass(frozen=True, slots=True)
class QuantizedMatrix:
    """Affine-quantized ``(out, in)`` weight for ``mx.quantized_matmul``."""

    weight: array
    scales: array
    biases: array
    bits: int


def parse_quantize(quantize: object) -> int | None:
    """Return the bit width of a report-decoder quantization mode, or None for none."""
    if quantize is None:
        return None
    if isinstance(quantize, str) and quantize in QUANTIZE_BITS:
        return QUANTIZE_BITS[quantize]
    raise InvalidInputError(f"quantize must be '8bit' or None; got {quantize!r}")


@dataclass(frozen=True)
class DecoderProfile:
    """LLaMA dimensions; RadLLaMA-7b is LLaMA-2 7B with a 32,000-token vocabulary."""

    vocab: int = 32000
    hidden: int = 4096
    intermediate: int = 11008
    layers: int = 32
    heads: int = 32
    rope_theta: float = 10000.0
    rms_norm_eps: float = 1e-5

    def __post_init__(self) -> None:
        sizes = (self.vocab, self.hidden, self.intermediate, self.layers, self.heads)
        if any(type(value) is not int or value <= 0 for value in sizes):
            raise ValueError("Merlin decoder dimensions must be positive integers")
        if self.hidden % self.heads or (self.hidden // self.heads) % 2:
            raise ValueError("hidden must divide into heads of even width")
        if self.layers < DECODER_SHARDS:
            raise ValueError(f"The decoder needs at least {DECODER_SHARDS} layers")
        if not all(math.isfinite(x) and x > 0 for x in (self.rope_theta, self.rms_norm_eps)):
            raise ValueError("rope_theta and rms_norm_eps must be finite and positive")


def shard_of(layer: int, profile: DecoderProfile) -> int:
    """Contiguous layer ranges per shard; embeddings go first and the output head last."""
    return layer * DECODER_SHARDS // profile.layers


# The final norm and output projection stay FP32 in every bundle. Greedy decoding keeps the
# highest score, so FP16 scores break near-ties differently: on 21 CTs, FP32 scores matched
# upstream on one more of 273 sections for 0.26 GB.
OUTPUT_TENSORS = ("norm.weight", "lm_head.weight")


def decoder_shapes(profile: DecoderProfile, shard: int) -> dict[str, tuple[int, ...]]:
    """LLaMA tensors in one decoder shard, (out, in) order, LoRA merged into q and v."""
    hidden, inner = profile.hidden, profile.intermediate
    shapes: dict[str, tuple[int, ...]] = {}
    if shard == 0:
        shapes["embed_tokens.weight"] = (profile.vocab, hidden)
    for layer in range(profile.layers):
        if shard_of(layer, profile) != shard:
            continue
        key = f"layers.{layer}"
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            shapes[f"{key}.self_attn.{name}.weight"] = (hidden, hidden)
        shapes[f"{key}.mlp.gate_proj.weight"] = (inner, hidden)
        shapes[f"{key}.mlp.up_proj.weight"] = (inner, hidden)
        shapes[f"{key}.mlp.down_proj.weight"] = (hidden, inner)
        shapes[f"{key}.input_layernorm.weight"] = (hidden,)
        shapes[f"{key}.post_attention_layernorm.weight"] = (hidden,)
    if shard == DECODER_SHARDS - 1:
        shapes["norm.weight"] = (hidden,)
        shapes["lm_head.weight"] = (profile.vocab, hidden)
    return shapes


def image_shapes(image: Profile, profile: DecoderProfile) -> dict[str, tuple[int, ...]]:
    """The FP32 image backbone and the 2,048-to-hidden adapter."""
    return expected_shapes(image) | {
        "adapter.weight": (profile.hidden, IMAGE_FEATURES),
        "adapter.bias": (profile.hidden,),
    }


@dataclass(frozen=True)
class ReportConfig:
    image: Profile
    decoder: DecoderProfile
    dtype: DecoderDtype


def read_report_config(root: Path) -> ReportConfig:
    """Validate the converted report bundle's format, precision and dimensions."""
    config = read_json_object(root / "config.json", "Merlin report configuration")
    if config.get("format") != REPORT_FORMAT:
        raise ValueError(f"Merlin report bundle format must be {REPORT_FORMAT!r}")
    dtype = config.get("decoder_dtype")
    if dtype not in ("float32", "float16"):
        raise ValueError("Merlin report decoder_dtype must be 'float32' or 'float16'")
    depths = config.get("depths")
    if not isinstance(depths, list) or not all(
        type(item) is int for item in cast(list[object], depths)
    ):
        raise ValueError("Merlin report bundle depths must be an integer list")
    sizes = [config.get(name) for name in ("vocab", "hidden", "intermediate", "layers", "heads")]
    if not all(type(value) is int for value in sizes):
        raise ValueError("Merlin report bundle needs integer decoder dimensions")
    floats = [config.get(name) for name in ("rope_theta", "rms_norm_eps")]
    if not all(type(value) is float for value in floats):
        raise ValueError("Merlin report bundle needs float rope_theta and rms_norm_eps")
    return ReportConfig(
        Profile(tuple(cast(list[int], depths))),
        DecoderProfile(*cast(list[int], sizes), *cast(list[float], floats)),
        dtype,
    )


class _Encoding(Protocol):
    @property
    def ids(self) -> list[int]: ...


class ReportTokenizer(Protocol):
    """The part of ``tokenizers.Tokenizer`` the generator uses."""

    def encode(self, sequence: str) -> _Encoding: ...
    def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str: ...
    def get_vocab(self) -> dict[str, int]: ...
    def no_padding(self) -> None: ...
    def no_truncation(self) -> None: ...


def read_report_tokenizer(path: Path, vocab_size: int) -> ReportTokenizer:
    """Load RadLLaMA's ``tokenizer.json``; nothing is downloaded."""
    from_file = cast(
        Callable[[str], ReportTokenizer], importlib.import_module("tokenizers").Tokenizer.from_file
    )
    tokenizer = load_tokenizer_file(path, from_file)
    vocab = tokenizer.get_vocab()
    if vocab.get("<s>") != BOS_ID or vocab.get("</s>") != EOS_ID:
        raise ValueError("Tokenizer does not match RadLLaMA's start and end tokens")
    if len(vocab) != vocab_size or set(vocab.values()) != set(range(vocab_size)):
        raise ValueError("Tokenizer does not match the RadLLaMA vocabulary")
    # Each organ prompt is encoded alone. Saved batch settings can cut it
    # short or add padding tokens that the decoder would treat as prompt text.
    tokenizer.no_padding()
    tokenizer.no_truncation()
    # Upstream prepends BOS and never appends EOS to the prompt.
    if tokenizer.encode("").ids != [BOS_ID]:
        raise ValueError("Tokenizer does not match RadLLaMA's prompt special tokens")
    return tokenizer


def prompt(organ_system: str) -> str:
    return f"Generate a radiology report for {organ_system}{SECTION_END}\n"


@dataclass(frozen=True)
class Section:
    """One organ system's text, as upstream keeps it: everything before the first "###"."""

    organ_system: str
    text: str
    tokens: tuple[int, ...]
    stop: Stop


class ReportGenerator:
    """Preserve ``Clip3DForTextGeneration.generate`` with the demo's decoding settings.

    The backbone's final grid is flattened depth, height, width first into image
    tokens, as upstream's ``flatten(start_dim=2)`` of (B,C,D,H,W), and the adapter
    maps each to the decoder width. The prompt follows without its start token.
    Every scan is decoded alone, as upstream with batch size one, and the image
    tokens' keys and values are computed once and shared by all organ systems:
    the attention is causal and they come first. Each section stops at the end
    token, at the first "###" or after 128 new tokens; upstream keeps only the
    text before the first "###", so stopping there changes no output.

    ``quantized`` holds the decoder projections that ``load_report_generator``
    quantized; they are absent from ``decoder``. ``image`` is None for a decoder
    that only reads prefixes from ``image_prefixes``.
    """

    def __init__(
        self,
        image: ImageBackbone | None,
        adapter: dict[str, array],
        decoder: dict[str, array],
        profile: DecoderProfile,
        tokenizer: ReportTokenizer,
        *,
        quantized: Mapping[str, QuantizedMatrix] | None = None,
    ) -> None:
        runtime = import_mlx()
        self._evaluate = runtime.eval
        import mlx.core as mx

        self._mx = mx
        self.image = image
        self.adapter = adapter
        self.weights = decoder
        self.quantized_weights: dict[str, QuantizedMatrix] = dict(quantized or {})
        self.profile = profile
        self.dtype = decoder["embed_tokens.weight"].dtype
        self.precision: DecoderDtype = "float16" if self.dtype == mx.float16 else "float32"
        self._width = profile.hidden // profile.heads
        self._tokenizer = tokenizer
        self._prompts: dict[str, list[int]] = {}
        for organ in ORGAN_SYSTEMS:
            ids = self._tokenizer.encode(prompt(organ)).ids
            # Upstream drops the start token: the image tokens precede the prompt.
            if len(ids) < 2 or ids[0] != BOS_ID or max(ids) >= profile.vocab:
                raise ValueError("Tokenizer does not match RadLLaMA's vocabulary")
            self._prompts[organ] = ids[1:]

    def _linear(self, x: array, key: str) -> array:
        packed = self.quantized_weights.get(key)
        if packed is None:
            return x @ self.weights[key].T
        return self._mx.quantized_matmul(
            x,
            packed.weight,
            scales=packed.scales,
            biases=packed.biases,
            transpose=True,
            group_size=QUANTIZE_GROUP_SIZE,
            bits=packed.bits,
        )

    def _norm(self, x: array, key: str) -> array:
        return self._mx.fast.rms_norm(x, self.weights[key], self.profile.rms_norm_eps)

    def _heads(self, x: array) -> array:
        length = int(x.shape[1])
        shape = (1, length, self.profile.heads, self._width)
        return self._mx.transpose(self._mx.reshape(x, shape), (0, 2, 1, 3))

    def _forward(self, x: array, cache: list[tuple[array, array]], offset: int) -> array:
        """Run (1, L, hidden) inputs at positions offset..offset+L-1 and extend the cache."""
        mx, profile = self._mx, self.profile
        length = int(x.shape[1])
        end = offset + length
        for layer, (keys, values) in enumerate(cache):
            key = f"layers.{layer}"
            h = self._norm(x, f"{key}.input_layernorm.weight")
            query, new_keys, new_values = (
                self._heads(self._linear(h, f"{key}.self_attn.{name}.weight"))
                for name in ("q_proj", "k_proj", "v_proj")
            )
            # LLaMA's rotary embedding rotates the two halves of each head.
            query, new_keys = (
                mx.fast.rope(
                    value,
                    self._width,
                    traditional=False,
                    base=profile.rope_theta,
                    scale=1.0,
                    offset=offset,
                )
                for value in (query, new_keys)
            )
            keys[:, :, offset:end, :] = new_keys
            values[:, :, offset:end, :] = new_values
            attended = mx.fast.scaled_dot_product_attention(
                query,
                keys[:, :, :end, :],
                values[:, :, :end, :],
                scale=self._width**-0.5,
                mask="causal" if length > 1 else None,
            )
            attended = mx.reshape(mx.transpose(attended, (0, 2, 1, 3)), (1, length, -1))
            x = x + self._linear(attended, f"{key}.self_attn.o_proj.weight")
            h = self._norm(x, f"{key}.post_attention_layernorm.weight")
            gate = self._linear(h, f"{key}.mlp.gate_proj.weight")
            up = self._linear(h, f"{key}.mlp.up_proj.weight")
            x = x + self._linear(gate * mx.sigmoid(gate) * up, f"{key}.mlp.down_proj.weight")
        return x

    def _logits(self, x: array) -> array:
        """Float32 scores of the next token after the last position."""
        mx = self._mx
        last = mx.fast.rms_norm(
            x[:, -1, :].astype(mx.float32), self.weights["norm.weight"], self.profile.rms_norm_eps
        )
        return self._linear(last, "lm_head.weight")[0]

    def _choose(self, logits: array, generated: list[int]) -> int:
        """Greedy choice after Hugging Face's repetition penalty on the generated tokens."""
        mx = self._mx
        if generated:
            seen = mx.array(sorted(set(generated)), dtype=mx.int32)
            picked = logits[seen]
            logits[seen] = mx.where(
                picked < 0, picked * REPETITION_PENALTY, picked / REPETITION_PENALTY
            )
        # A NaN can win argmax and decode as an invisible special token.
        winner = mx.argmax(logits)
        finite = mx.all(mx.isfinite(logits))
        self._evaluate(winner, finite)
        if not bool(finite.item()):
            raise ValueError("Merlin produced nonfinite report token scores")
        return cast(int, winner.item())

    def image_tokens(self, volume: array) -> array:
        """Adapter outputs (B, tokens, hidden) in the decoder's dtype."""
        if self.image is None:
            raise ValueError("This report generator was built without its image backbone")
        return image_prefixes(self.image, self.adapter, volume, self.dtype)

    def _section(self, organ: str, cache: list[tuple[array, array]], start: int) -> Section:
        mx = self._mx
        ids = self._prompts[organ]
        embed = self.weights["embed_tokens.weight"]
        x = self._forward(embed[mx.array(ids, dtype=mx.int32)][None], cache, start)
        offset = start + len(ids)
        generated: list[int] = []
        stop: Stop = "length"
        while len(generated) < MAX_NEW_TOKENS:
            token = self._choose(self._logits(x), generated)
            generated.append(token)
            if token == EOS_ID:
                stop = "eos"
                break
            if SECTION_END in self._tokenizer.decode(generated, skip_special_tokens=True):
                stop = "section_end"
                break
            x = self._forward(embed[mx.array([token], dtype=mx.int32)][None], cache, offset)
            offset += 1
        text = self._tokenizer.decode(generated, skip_special_tokens=True)
        return Section(organ, text.split(SECTION_END)[0], tuple(generated), stop)

    def _check_systems(self, organ_systems: Sequence[str]) -> None:
        unknown = [organ for organ in organ_systems if organ not in self._prompts]
        if unknown or not organ_systems:
            raise ValueError(f"organ_systems must be a nonempty subset of {ORGAN_SYSTEMS}")

    def generate(
        self, volume: array, organ_systems: Sequence[str] = ORGAN_SYSTEMS
    ) -> list[list[Section]]:
        """One list of sections per scan, in the requested organ-system order."""
        self._check_systems(organ_systems)
        return self.decode_prefixes(self.image_tokens(volume), organ_systems)

    def decode_prefixes(
        self, prefixes: array, organ_systems: Sequence[str] = ORGAN_SYSTEMS
    ) -> list[list[Section]]:
        """Sections for adapter outputs from ``image_tokens`` or ``image_prefixes``."""
        mx = self._mx
        self._check_systems(organ_systems)
        longest = max(len(self._prompts[organ]) for organ in organ_systems)
        reports: list[list[Section]] = []
        with mx.stream(mx.gpu):
            for scan in range(int(prefixes.shape[0])):
                prefix = prefixes[scan : scan + 1]
                start = int(prefix.shape[1])
                shape = (1, self.profile.heads, start + longest + MAX_NEW_TOKENS, self._width)
                cache = [
                    (mx.zeros(shape, dtype=self.dtype), mx.zeros(shape, dtype=self.dtype))
                    for _ in range(self.profile.layers)
                ]
                self._forward(prefix, cache, 0)
                self._evaluate(cache)
                reports.append([self._section(organ, cache, start) for organ in organ_systems])
                del cache
                mx.clear_cache()
        return reports


def image_prefixes(
    image: ImageBackbone, adapter: dict[str, array], volume: array, dtype: Dtype
) -> array:
    """Adapter outputs (B, tokens, hidden) in the decoder's ``dtype``."""
    runtime = import_mlx()
    import mlx.core as mx

    grid = image.grid(volume)
    with mx.stream(mx.gpu):
        tokens = mx.reshape(grid, (int(grid.shape[0]), -1, IMAGE_FEATURES))
        projected = mx.addmm(adapter["adapter.bias"], tokens, adapter["adapter.weight"].T)
        projected = projected.astype(dtype)
        # A finite FP32 adapter output can overflow the FP16 decoder.
        finite = mx.all(mx.isfinite(projected))
        runtime.eval(projected, finite)
    if not bool(finite.item()):
        raise ValueError("Merlin produced nonfinite report image tokens")
    del grid
    mx.clear_cache()
    return projected


def _load_image(
    root: Path, config: ReportConfig, *, prepare_for_reuse: bool
) -> tuple[ImageBackbone, dict[str, array]]:
    image = load_tensors(
        root / "image.safetensors",
        model_id=REPORT_MODEL_ID,
        label="Merlin report image",
        shapes=image_shapes(config.image, config.decoder),
    )
    adapter = {name: image.pop(name) for name in ("adapter.weight", "adapter.bias")}
    return ImageBackbone(image, config.image, prepare_for_reuse=prepare_for_reuse), adapter


def _validate_safetensors_headers(
    path: Path, shapes: Mapping[str, tuple[int, ...]], dtypes: Mapping[str, Dtype]
) -> dict[str, array]:
    """Open a safetensors file lazily and check names, shapes and dtypes as ``load_tensors``.

    ``medmlx_core.weights.load_tensors`` reads every tensor at once; the quantized
    loader needs them unread so that it can quantize one layer at a time.
    """
    import mlx.core as mx

    try:
        loaded = mx.load(str(path), format="safetensors")
    except (OSError, RuntimeError, ValueError) as error:
        raise AssetNotReadyError(
            f"Merlin report decoder weights {path}: cannot read: {error}",
            reason=f"unreadable {path.name}",
        ) from error
    if not isinstance(loaded, dict):
        raise AssetNotReadyError(
            f"Merlin report decoder weights {path}: not a tensor mapping",
            reason=f"unreadable {path.name}",
        )
    tensors = {str(name): value for name, value in loaded.items()}
    missing = sorted(shapes.keys() - tensors.keys())
    unexpected = sorted(tensors.keys() - shapes.keys())
    if missing or unexpected:
        raise AssetNotReadyError(
            f"Merlin report decoder weights {path}: tensor names differ; missing {missing[:4]}, "
            f"unexpected {unexpected[:4]} ({len(missing)} missing, {len(unexpected)} unexpected)",
            reason=f"mismatched {path.name}",
        )
    for name, value in tensors.items():
        if tuple(value.shape) != tuple(shapes[name]):
            raise AssetNotReadyError(
                f"Merlin report decoder weights {path}: tensor {name} has shape "
                f"{tuple(value.shape)}, expected {tuple(shapes[name])}",
                reason=f"mismatched {path.name}",
            )
        expected = dtypes.get(name, mx.float32)
        if value.dtype != expected:
            raise AssetNotReadyError(
                f"Merlin report decoder weights {path}: tensor {name} has dtype {value.dtype}, "
                f"expected {expected}",
                reason=f"mismatched {path.name}",
            )
    return tensors


def _load_quantized_decoder_shard(
    path: Path,
    shapes: Mapping[str, tuple[int, ...]],
    dtypes: Mapping[str, Dtype],
    bits: int,
    decoder: dict[str, array],
    quantized: dict[str, QuantizedMatrix],
) -> None:
    """Check and quantize one decoder shard a layer at a time.

    Quantizing each layer as it is read keeps only one layer's FP16 weights
    beside the packed ones. The embedding, norms and FP32 output tensors stay
    unquantized in ``decoder``.
    """
    runtime = import_mlx()
    import mlx.core as mx

    tensors = _validate_safetensors_headers(path, shapes, dtypes)
    groups: dict[str, list[str]] = {}
    for name in tensors:
        groups.setdefault(".".join(name.split(".")[:2]), []).append(name)
    for names in groups.values():
        checks = [mx.all(mx.isfinite(mx.reshape(tensors[name], (-1,)))) for name in names]
        packed: dict[str, QuantizedMatrix] = {}
        for name in names:
            if name.startswith("layers.") and tensors[name].ndim == 2:
                weight, scales, biases = mx.quantize(
                    tensors.pop(name), group_size=QUANTIZE_GROUP_SIZE, bits=bits, mode="affine"
                )
                packed[name] = QuantizedMatrix(weight, scales, biases, bits)
        dense = {name: tensors.pop(name) for name in names if name not in packed}
        runtime.eval(
            checks,
            list(dense.values()),
            [(matrix.weight, matrix.scales, matrix.biases) for matrix in packed.values()],
        )
        for name, check in zip(names, checks, strict=True):
            if not bool(check.item()):
                raise AssetNotReadyError(
                    f"Merlin report decoder weights {path}: tensor {name} has non-finite values",
                    reason=f"mismatched {path.name}",
                )
        quantized |= packed
        decoder |= dense
    mx.clear_cache()


def _load_decoder(
    root: Path, config: ReportConfig, bits: int | None
) -> tuple[dict[str, array], dict[str, QuantizedMatrix]]:
    import mlx.core as mx

    dtype = mx.float16 if config.dtype == "float16" else mx.float32
    decoder: dict[str, array] = {}
    quantized: dict[str, QuantizedMatrix] = {}
    for shard, name in enumerate(DECODER_FILES):
        shapes = decoder_shapes(config.decoder, shard)
        if bits is None:
            decoder |= load_tensors(
                root / name,
                model_id=REPORT_MODEL_ID,
                label="Merlin report decoder",
                shapes=shapes,
                dtypes={key: dtype for key in shapes if key not in OUTPUT_TENSORS},
            )
        else:
            dtypes = {key: dtype for key in shapes if key not in OUTPUT_TENSORS}
            _load_quantized_decoder_shard(root / name, shapes, dtypes, bits, decoder, quantized)
    return decoder, quantized


def load_report_generator(
    bundle: str | Path, *, prepare_for_reuse: bool = True, quantize: Quantize | None = None
) -> ReportGenerator:
    """Load a converted report bundle; never unpickle at inference."""
    bits = parse_quantize(quantize)
    root = Path(bundle)
    config = read_report_config(root)
    tokenizer = read_report_tokenizer(root / "tokenizer.json", config.decoder.vocab)
    backbone, adapter = _load_image(root, config, prepare_for_reuse=prepare_for_reuse)
    decoder, quantized = _load_decoder(root, config, bits)
    return ReportGenerator(
        backbone, adapter, decoder, config.decoder, tokenizer, quantized=quantized
    )


def run_report_bundle(
    bundle: str | Path,
    volume: array,
    organ_systems: Sequence[str] = ORGAN_SYSTEMS,
    *,
    quantize: Quantize | None = None,
) -> tuple[list[list[Section]], DecoderDtype]:
    """Generate one CT's sections with the image backbone and decoder never both resident.

    The backbone encodes the CT and is freed before the decoder loads. Loading
    errors propagate as raised; encoding and decoding errors become
    ``ModelExecutionError``.
    """
    bits = parse_quantize(quantize)
    root = Path(bundle)
    config = read_report_config(root)
    tokenizer = read_report_tokenizer(root / "tokenizer.json", config.decoder.vocab)
    import mlx.core as mx

    backbone, adapter = _load_image(root, config, prepare_for_reuse=False)
    dtype = mx.float16 if config.dtype == "float16" else mx.float32
    try:
        prefixes = image_prefixes(backbone, adapter, volume, dtype)
    except (ValueError, RuntimeError) as error:
        raise ModelExecutionError(f"Merlin report generation failed: {error}") from error
    del backbone, adapter
    mx.clear_cache()
    decoder, quantized = _load_decoder(root, config, bits)
    generator = ReportGenerator(None, {}, decoder, config.decoder, tokenizer, quantized=quantized)
    try:
        return generator.decode_prefixes(prefixes, organ_systems), generator.precision
    except (ValueError, RuntimeError) as error:
        raise ModelExecutionError(f"Merlin report generation failed: {error}") from error
