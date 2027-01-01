"""Merlin's Clinical-Longformer report encoder and shared image-text projection in MLX."""

from __future__ import annotations

import importlib
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, cast

from medmlx_core.runtime import import_mlx
from medmlx_core.weights import load_tensors

from merlin_mlx.bundle import load_tokenizer_file, read_json_object

if TYPE_CHECKING:
    from mlx.core import array

TEXT_FORMAT = "merlin-mlx-text"
TEXT_MODEL_ID = "merlin-text"
PAD_ID = 1
# Joint image-text space and the image features it projects from.
EMBEDDING = 512
IMAGE_FEATURES = 2048
LAYER_NORM_EPS = 1e-5
# Layers evaluated together. A long report built as one graph can hold buffers from
# all 12 layers: 1.21 GB for 1,024 tokens on an M5 Max, against 0.64 GB in pairs.
_LAYER_BARRIER_STRIDE = 2
# nltk's wordpunct_tokenize, which upstream applies after lowercasing.
_WORD_PUNCT = re.compile(r"\w+|[^\w\s]+")


@dataclass(frozen=True)
class TextProfile:
    """Longformer dimensions; upstream uses Clinical-Longformer with 1,024-token input."""

    vocab: int = 50265
    positions: int = 4098
    hidden: int = 768
    heads: int = 12
    intermediate: int = 3072
    layers: int = 12
    attention_window: int = 512
    max_length: int = 1024

    def __post_init__(self) -> None:
        values = (
            self.vocab,
            self.positions,
            self.hidden,
            self.heads,
            self.intermediate,
            self.layers,
            self.attention_window,
            self.max_length,
        )
        if any(type(value) is not int or value <= 0 for value in values):
            raise ValueError("Merlin text dimensions must be positive integers")
        if self.hidden % self.heads or self.attention_window % 2:
            raise ValueError("hidden must divide into heads and attention_window must be even")
        if self.max_length + PAD_ID + 1 > self.positions:
            raise ValueError("max_length exceeds the position table")


class Encoding(Protocol):
    @property
    def ids(self) -> list[int]: ...
    @property
    def overflowing(self) -> list[object]: ...


class Tokenizer(Protocol):
    """The part of ``tokenizers.Tokenizer`` Merlin uses."""

    def no_padding(self) -> None: ...
    def enable_truncation(self, max_length: int) -> None: ...
    def encode(self, sequence: str) -> Encoding: ...
    def get_vocab(self) -> dict[str, int]: ...


def read_tokenizer(path: Path, vocab_size: int) -> Tokenizer:
    """Load a local ``tokenizer.json``; nothing is downloaded."""
    from_file = cast(
        Callable[[str], Tokenizer], importlib.import_module("tokenizers").Tokenizer.from_file
    )
    tokenizer = load_tokenizer_file(path, from_file)
    # Check the start/end pair in the same unpadded mode used for inference.
    tokenizer.no_padding()
    vocab = tokenizer.get_vocab()
    if (
        vocab.get("<pad>") != PAD_ID
        or len(vocab) != vocab_size
        or set(vocab.values()) != set(range(vocab_size))
        or tokenizer.encode("").ids != [0, 2]
    ):
        raise ValueError("Tokenizer does not match the Longformer vocabulary or special tokens")
    return tokenizer


def sanitize(report: str) -> str:
    """Upstream ``sanitize_report``: lowercase, then join word and punctuation runs."""
    return " ".join(_WORD_PUNCT.findall(report.lower()))


def text_shapes(profile: TextProfile) -> dict[str, tuple[int, ...]]:
    """Longformer tensors the local-attention forward uses, in PyTorch (out, in) order."""
    hidden, inner = profile.hidden, profile.intermediate
    shapes: dict[str, tuple[int, ...]] = {
        "embeddings.word_embeddings.weight": (profile.vocab, hidden),
        "embeddings.position_embeddings.weight": (profile.positions, hidden),
        "embeddings.token_type_embeddings.weight": (1, hidden),
        "embeddings.LayerNorm.weight": (hidden,),
        "embeddings.LayerNorm.bias": (hidden,),
    }
    for layer in range(profile.layers):
        key = f"encoder.layer.{layer}"
        for name, (rows, columns) in {
            "attention.self.query": (hidden, hidden),
            "attention.self.key": (hidden, hidden),
            "attention.self.value": (hidden, hidden),
            "attention.output.dense": (hidden, hidden),
            "intermediate.dense": (inner, hidden),
            "output.dense": (hidden, inner),
        }.items():
            shapes[f"{key}.{name}.weight"] = (rows, columns)
            shapes[f"{key}.{name}.bias"] = (rows,)
        for name in ("attention.output.LayerNorm", "output.LayerNorm"):
            shapes[f"{key}.{name}.weight"] = (hidden,)
            shapes[f"{key}.{name}.bias"] = (hidden,)
    return shapes


def projection_shapes(profile: TextProfile) -> dict[str, tuple[int, ...]]:
    """Text ``linear_layer`` and the image ``contrastive_head`` as dense layers."""
    return {
        "text.weight": (EMBEDDING, profile.hidden),
        "text.bias": (EMBEDDING,),
        "image.weight": (EMBEDDING, IMAGE_FEATURES),
        "image.bias": (EMBEDDING,),
    }


def read_text_profile(root: Path) -> TextProfile:
    """Validate the converted text bundle's format, precision and dimensions."""
    config = read_json_object(root / "config.json", "Merlin text configuration")
    for field, expected in (("format", TEXT_FORMAT), ("dtype", "float32")):
        if config.get(field) != expected:
            raise ValueError(f"Merlin text bundle {field} must be {expected!r}")
    names = (
        "vocab",
        "positions",
        "hidden",
        "heads",
        "intermediate",
        "layers",
        "attention_window",
        "max_length",
    )
    values = [config.get(name) for name in names]
    if not all(type(value) is int for value in values):
        raise ValueError(f"Merlin text bundle needs integer {', '.join(names)}")
    return TextProfile(*cast(list[int], values))


@dataclass(frozen=True)
class TextEncoding:
    """Unit-length embeddings, one row per text, with each text's token count."""

    embeddings: array
    tokens: tuple[int, ...]
    truncated: tuple[bool, ...]


class TextEncoder:
    """Preserve Merlin's ``encode_text`` followed by the model's L2 normalization.

    Each text is sanitized as upstream, tokenized with Longformer's byte-level BPE
    (start and end tokens, truncated to ``max_length``) and encoded alone, so no
    padding enters. Longformer attention without global tokens lets each token
    see keys at most ``attention_window // 2`` positions away; the band mask
    reproduces it exactly. The start token's final state passes through the
    768-to-512 projection and is normalized to unit length.
    """

    def __init__(
        self, weights: dict[str, array], profile: TextProfile, tokenizer: Tokenizer
    ) -> None:
        # The runtime types ``eval``; the module types everything else.
        runtime = import_mlx()
        self._evaluate = runtime.eval
        import mlx.core as mx

        self._mx = mx
        self.weights = weights
        self.profile = profile
        self._tokenizer = tokenizer
        self._tokenizer.enable_truncation(max_length=profile.max_length)

    def tokenize(self, text: str) -> tuple[list[int], bool]:
        encoding = self._tokenizer.encode(sanitize(text))
        return encoding.ids, bool(encoding.overflowing)

    def _linear(self, x: array, key: str) -> array:
        return self._mx.addmm(self.weights[f"{key}.bias"], x, self.weights[f"{key}.weight"].T)

    def _norm(self, x: array, key: str) -> array:
        return self._mx.fast.layer_norm(
            x, self.weights[f"{key}.weight"], self.weights[f"{key}.bias"], LAYER_NORM_EPS
        )

    def _band(self, length: int) -> array | None:
        """Additive mask for keys beyond the one-sided window; None when all are within it."""
        mx = self._mx
        reach = self.profile.attention_window // 2
        if length <= reach + 1:
            return None
        index = mx.arange(length)
        distance = mx.abs(index[:, None] - index[None, :])
        return mx.where(distance <= reach, mx.array(0.0), mx.array(-mx.inf))

    def hidden_states(self, ids: list[int]) -> array:
        """Final Longformer hidden states, shape (1, tokens, hidden)."""
        mx, w, profile = self._mx, self.weights, self.profile
        tokens = mx.array(ids, dtype=mx.int32)[None]
        length = len(ids)
        # RoBERTa positions count from the padding index; no padding is present here.
        positions = mx.arange(PAD_ID + 1, PAD_ID + 1 + length)[None]
        x = (
            w["embeddings.word_embeddings.weight"][tokens]
            + w["embeddings.position_embeddings.weight"][positions]
            + w["embeddings.token_type_embeddings.weight"][0]
        )
        x = self._norm(x, "embeddings.LayerNorm")
        heads, width = profile.heads, profile.hidden // profile.heads
        mask = self._band(length)

        def split(value: array) -> array:
            return mx.transpose(mx.reshape(value, (1, length, heads, width)), (0, 2, 1, 3))

        for layer in range(profile.layers):
            key = f"encoder.layer.{layer}"
            # Longformer divides the queries by sqrt(head width) before the product.
            query = split(self._linear(x, f"{key}.attention.self.query") / width**0.5)
            keys = split(self._linear(x, f"{key}.attention.self.key"))
            values = split(self._linear(x, f"{key}.attention.self.value"))
            attended = mx.fast.scaled_dot_product_attention(
                query, keys, values, scale=1.0, mask=mask
            )
            attended = attended.transpose(0, 2, 1, 3).reshape(1, length, profile.hidden)
            x = self._norm(
                self._linear(attended, f"{key}.attention.output.dense") + x,
                f"{key}.attention.output.LayerNorm",
            )
            inner = self._linear(x, f"{key}.intermediate.dense")
            # PyTorch's exact GELU: x * 0.5 * (1 + erf(x / sqrt(2))).
            inner = inner * 0.5 * (1.0 + mx.erf(inner * 0.7071067811865476))
            x = self._norm(
                self._linear(inner, f"{key}.output.dense") + x, f"{key}.output.LayerNorm"
            )
            if (layer + 1) % _LAYER_BARRIER_STRIDE == 0:
                self._evaluate(x)
        return x

    def encode(self, texts: list[str]) -> TextEncoding:
        mx = self._mx
        rows: list[array] = []
        counts: list[int] = []
        truncated: list[bool] = []
        with mx.stream(mx.gpu):
            for text in texts:
                ids, cut = self.tokenize(text)
                cls = self.hidden_states(ids)[:, 0]
                row = self._linear(cls, "text")
                self._evaluate(row)
                rows.append(row)
                counts.append(len(ids))
                truncated.append(cut)
            embeddings = self._normalize(mx.concatenate(rows))
        return TextEncoding(embeddings, tuple(counts), tuple(truncated))

    def project_image(self, pooled: array) -> array:
        """Map (B, 2048) pooled image features to unit-length shared-space embeddings."""
        mx = self._mx
        with mx.stream(mx.gpu):
            return self._normalize(self._linear(pooled, "image"))

    def _normalize(self, values: array) -> array:
        """Divide each row by its L2 norm, as upstream's ``x / x.norm(dim=-1, keepdim=True)``."""
        mx = self._mx
        norms = mx.linalg.norm(values, axis=-1, keepdims=True)
        embeddings = values / norms
        # A finite projection can overflow its float32 norm and silently score zero.
        valid = mx.all(mx.isfinite(norms) & (norms > 0)) & mx.all(mx.isfinite(embeddings))
        self._evaluate(embeddings, valid)
        if not bool(valid.item()):
            raise ValueError("Merlin cannot normalize zero or nonfinite embedding norms")
        return embeddings


def load_text_encoder(bundle: str | Path) -> TextEncoder:
    """Load a converted text bundle; never unpickle at inference."""
    root = Path(bundle)
    profile = read_text_profile(root)
    tokenizer = read_tokenizer(root / "tokenizer.json", profile.vocab)
    weights = load_tensors(
        root / "text.safetensors",
        model_id=TEXT_MODEL_ID,
        label="Merlin text",
        shapes=text_shapes(profile),
    )
    weights |= load_tensors(
        root / "projection.safetensors",
        model_id=TEXT_MODEL_ID,
        label="Merlin projection",
        shapes=projection_shapes(profile),
    )
    return TextEncoder(weights, profile, tokenizer)
