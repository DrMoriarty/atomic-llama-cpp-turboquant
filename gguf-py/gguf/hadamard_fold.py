from __future__ import annotations

import json
import logging
import math
import re
from pathlib import Path
from typing import Iterable, NamedTuple, Sequence

import numpy as np

from .constants import GGMLQuantizationType, GGUFEndian, GGUFValueType, Keys
from .gguf_reader import GGUFReader
from .gguf_writer import GGUFWriter
from .quants import quant_shape_to_byte_shape

logger = logging.getLogger(__name__)


HADAMARD_TRANSFORM = "normalized-sylvester-walsh-hadamard"
HADAMARD_AXIS = "input-last-dimension"
DEFAULT_BLOCK_SIZE = 512

# archs the runtime verified to apply the activation transform on every folded weight
# (llama-model.cpp load_hparams_hadamard)
SUPPORTED_ARCHS = {
    "llama", "qwen3", "qwen3moe", "qwen35", "qwen35moe", "qwen3next", "lfm3", "dflash", "flint",
}

# tensor kinds the runtime folds through build_lora_mm/build_lora_mm_id
_HADAMARD_WEIGHT_KINDS = (
    "attn_q", "attn_k", "attn_v", "attn_qkv", "attn_gate", "attn_output",
    "ffn_gate", "ffn_up", "ffn_down",
    "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps", "ffn_gate_up_exps",
    "ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp",
    "ssm_out", "nextn.draft_head",
    "shortconv.in_proj", "shortconv.out_proj",
)

# keep f64 scratch around 256 MB per fold step
_FOLD_CHUNK_ELEMS = 32 * 1024 * 1024


class HadamardFoldError(ValueError):
    pass


def is_foldable_weight_name(name: str, arch: str) -> bool:
    # mirrors llama_model_base::load_hparams_hadamard is_foldable_weight
    if name == "output.weight":
        return True
    if arch == "dflash" and name == "fc.weight":
        return True
    if not name.startswith("blk."):
        return False
    idx, sep, kind = name[4:].partition(".")
    if not sep or not idx.isdecimal():
        return False
    if arch == "dflash" and kind in ("attn_conv_proj.weight", "ffn_conv_proj.weight"):
        return True
    return any(kind == k + ".weight" for k in _HADAMARD_WEIGHT_KINDS)


def fwht(a: np.ndarray) -> np.ndarray:
    """Unnormalized Walsh-Hadamard transform along the last axis (size must be a power of two).

    Returns out[..., i] = sum_j (-1)^parity(i & j) * a[..., j], which is exactly the
    Sylvester-Hadamard matrix the runtime builds (row & col parity, llama-model.cpp
    load_tensors_hadamard), before its 1/sqrt(n) normalization.
    """
    a = np.ascontiguousarray(a)
    n = a.shape[-1]
    if n < 1 or (n & (n - 1)) != 0:
        raise HadamardFoldError(f"FWHT needs a power-of-two length, got {n}")
    h = 1
    while h < n:
        a = a.reshape(a.shape[:-1] + (n // (2 * h), 2, h))
        x = a[..., 0, :]
        y = a[..., 1, :]
        a = np.stack((x + y, x - y), axis=-2).reshape(a.shape[:-3] + (n,))
        h *= 2
    return a


def hadamard_matrix(block_size: int) -> np.ndarray:
    """The normalized block matrix the runtime uses: +1/-1 * 1/sqrt(n), H[row, col] by parity(row & col)."""
    if block_size < 1 or (block_size & (block_size - 1)) != 0:
        raise HadamardFoldError(f"block size must be a power of two, got {block_size}")
    row = np.arange(block_size, dtype=np.uint64)[:, None]
    col = np.arange(block_size, dtype=np.uint64)[None, :]
    x = row & col
    parity = np.zeros((block_size, block_size), dtype=np.uint64)
    for shift in range(block_size.bit_length()):
        parity ^= x >> shift
    parity &= 1
    scale = 1.0 / math.sqrt(block_size)
    return np.where(parity.astype(bool), -scale, scale).astype(np.float64)


def _tensor_to_f64(data: np.ndarray, ggml_type: GGMLQuantizationType) -> np.ndarray:
    if ggml_type == GGMLQuantizationType.F16:
        return data.astype(np.float64)
    if ggml_type == GGMLQuantizationType.F32:
        return data.astype(np.float64)
    if ggml_type == GGMLQuantizationType.BF16:
        bits = np.ascontiguousarray(data).reshape(-1).view(np.uint16)
        f32 = (bits.astype(np.uint32) << np.uint32(16)).view(np.float32)
        return f32.astype(np.float64).reshape(data.shape[:-1] + (data.shape[-1] // 2,))
    raise HadamardFoldError(f"unsupported tensor type for Hadamard folding: {ggml_type.name}")


def _f64_to_tensor(x: np.ndarray, ggml_type: GGMLQuantizationType) -> np.ndarray:
    if ggml_type == GGMLQuantizationType.F16:
        return x.astype(np.float16)
    if ggml_type == GGMLQuantizationType.F32:
        return x.astype(np.float32)
    if ggml_type == GGMLQuantizationType.BF16:
        # round to nearest even, like fp32 -> bf16 conversion in the backends
        u32 = x.astype(np.float32).view(np.uint32)
        rounded = u32 + np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
        bits = (rounded & np.uint32(0xFFFF0000)) >> np.uint32(16)
        return bits.astype(np.uint16).view(np.uint8).reshape(x.shape[:-1] + (x.shape[-1] * 2,))
    raise HadamardFoldError(f"unsupported tensor type for Hadamard folding: {ggml_type.name}")


def _fold_rows(rows: np.ndarray, block_size: int, signs: np.ndarray | None, inverse: bool) -> np.ndarray:
    """Rotate rows (..., input_dim) block by block; inverse=False is the weight fold, True its exact inverse."""
    out = np.empty_like(rows)
    scale = 1.0 / math.sqrt(block_size)
    n_rows = rows.shape[0]
    chunk_rows = max(1, _FOLD_CHUNK_ELEMS // rows.shape[1])
    for start in range(0, n_rows, chunk_rows):
        stop = min(start + chunk_rows, n_rows)
        chunk = rows[start:stop]
        if signs is not None and not inverse:
            chunk = chunk * signs
        blocks = fwht(chunk.reshape(-1, block_size)) * scale
        blocks = blocks.reshape(chunk.shape)
        if signs is not None and inverse:
            blocks = blocks * signs
        out[start:stop] = blocks
    return out


def fold_tensor(
    data: np.ndarray,
    ggml_type: GGMLQuantizationType,
    block_size: int,
    signs: np.ndarray | None = None,
    inverse: bool = False,
) -> np.ndarray:
    """Fold (or unfold) along the input axis (last numpy axis, GGUF ne[0]).

    Forward fold computes W_f = W * D * H: per block of block_size inputs, scale by the
    sign vector D, then apply the normalized Sylvester-Hadamard H. The runtime applies
    H * (D * x) to the activation, so W_f * (H * (D * x)) = W * x.
    """
    if block_size < 1 or (block_size & (block_size - 1)) != 0:
        raise HadamardFoldError(f"block size must be a power of two, got {block_size}")
    input_dim = data.shape[-1]
    if input_dim % block_size != 0:
        raise HadamardFoldError(
            f"block size {block_size} does not divide input dimension {input_dim}")
    if signs is not None:
        if signs.shape != (input_dim,):
            raise HadamardFoldError(
                f"sign vector length {signs.shape[0]} does not match input dimension {input_dim}")
        if not np.all(np.abs(signs) == 1):
            raise HadamardFoldError("sign vector values must be +/-1")
    rows = _tensor_to_f64(data, ggml_type)
    folded = _fold_rows(rows.reshape(-1, input_dim), block_size, signs, inverse)
    return _f64_to_tensor(folded.reshape(rows.shape), ggml_type)


def unfold_tensor(
    data: np.ndarray,
    ggml_type: GGMLQuantizationType,
    block_size: int,
    signs: np.ndarray | None = None,
) -> np.ndarray:
    """Exact inverse of fold_tensor: W = W_f * H * D (H and D are involutions)."""
    return fold_tensor(data, ggml_type, block_size, signs=signs, inverse=True)


def compute_sign_vectors(widths: Iterable[int], seed: int) -> dict[int, np.ndarray]:
    """Deterministic +/-1 vector per input width, the D the fold uses and the metadata records."""
    rng = np.random.default_rng(seed)
    return {width: (rng.integers(0, 2, size=width) * 2 - 1).astype(np.int64) for width in sorted(set(widths))}


def parse_signs_json(path: Path, block_size: int) -> dict[int, np.ndarray]:
    """Load a per-width sign table like the hadamard_packing.json signs dict: {"512": [1, -1, ...]}."""
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    signs = raw.get("signs", raw) if isinstance(raw, dict) else raw
    if not isinstance(signs, dict) or not signs:
        raise HadamardFoldError(f"{path}: sign table must be a non-empty object keyed by width")
    table: dict[int, np.ndarray] = {}
    for key, vec in signs.items():
        try:
            width = int(key)
        except (TypeError, ValueError) as e:
            raise HadamardFoldError(f"{path}: sign width {key!r} is not an integer") from e
        if not isinstance(vec, list) or len(vec) != width:
            raise HadamardFoldError(f"{path}: sign vector for width {width} has wrong length")
        if width <= 0 or width % block_size != 0:
            raise HadamardFoldError(
                f"{path}: sign width {width} must be a positive multiple of block size {block_size}")
        if any(v not in (1, -1) for v in vec):
            raise HadamardFoldError(f"{path}: sign values must be +/-1 (width {width})")
        table[width] = np.asarray(vec, dtype=np.int64)
    return table


def parse_selection(entries: Sequence[str], source: str) -> list[tuple[str, re.Pattern[str]]]:
    """Selection entries in the llama-quantize --tensor-type-file format: pattern[=type].

    The pattern is a regex matched with re.search against the full tensor name (an exact
    name is its own pattern); the =type part is accepted for file compatibility and ignored.
    """
    parsed: list[tuple[str, re.Pattern[str]]] = []
    for entry in entries:
        text = entry.strip()
        if not text or text.startswith("#"):
            continue
        pattern_text = text
        if "=" in text:
            pattern_text, _, type_part = text.partition("=")
            if type_part.strip().lower() not in ("ptq1_0", "pq2_0", "pq2_0m", ""):
                logger.warning("%s: ignoring tensor type '%s' for pattern '%s' (folding is type-agnostic)",
                               source, type_part, pattern_text)
        if not pattern_text:
            raise HadamardFoldError(f"{source}: empty tensor pattern in '{text}'")
        try:
            parsed.append((pattern_text, re.compile(pattern_text)))
        except re.error as e:
            raise HadamardFoldError(f"{source}: invalid tensor pattern '{pattern_text}': {e}") from e
    return parsed


class FoldResult(NamedTuple):
    weight_names: list[str]
    inverse_weight_names: list[str]
    sign_widths: list[int]
    sign_values: list[int]
    tied_output: bool
    version: int
    block_size: int
    sign_mode: str


def fold_gguf(
    input_path: Path | str,
    output_path: Path | str,
    patterns: Sequence[str],
    block_size: int = DEFAULT_BLOCK_SIZE,
    sign_mode: str = "identity",
    seed: int = 0,
    signs_json: Path | str | None = None,
    fold_embedding: bool = False,
    gdn_v_grouped: bool = False,
) -> FoldResult:
    """Fold selected matmul weights of a BF16/F16 GGUF with a block FWHT rotation and write prism.hadamard.* metadata.

    Patterns follow the llama-quantize --tensor-type-file entry format (exact name or regex,
    optionally suffixed with =type which is ignored). The output keeps every other tensor and
    metadata key unchanged, so llama-quantize can quantize it afterwards.
    """
    input_path = Path(input_path)
    output_path = Path(output_path)
    if block_size < 1 or (block_size & (block_size - 1)) != 0:
        raise HadamardFoldError(f"block size must be a power of two, got {block_size}")
    if sign_mode not in ("identity", "explicit"):
        raise HadamardFoldError(f"unsupported sign mode: {sign_mode!r}")
    if not patterns:
        raise HadamardFoldError("no tensor selection patterns given")

    reader = GGUFReader(input_path, mode="r")
    if reader.endianess != GGUFEndian.LITTLE:
        raise HadamardFoldError("only little-endian GGUF files are supported")

    hadamard_keys = [k for k in reader.fields if k.startswith("prism.hadamard.")]
    if hadamard_keys:
        raise HadamardFoldError(
            f"{input_path} already has {hadamard_keys[0]!r}; folding a folded model would corrupt it")

    arch_field = reader.get_field(Keys.General.ARCHITECTURE)
    arch = arch_field.contents() if arch_field else ""
    if not isinstance(arch, str) or arch not in SUPPORTED_ARCHS:
        raise HadamardFoldError(
            f"architecture {arch!r} is not verified to apply the Hadamard activation transform "
            f"(supported: {', '.join(sorted(SUPPORTED_ARCHS))})")

    selection = parse_selection(patterns, "tensor patterns")
    tensors_by_name = {t.name: t for t in reader.tensors}

    # fold_embedding folds token_embd.weight as an inverse-after-lookup latent table
    forward_names: list[str] = []
    inverse_names: list[str] = []
    for name in tensors_by_name:
        if not any(rx.search(name) for _, rx in selection):
            continue
        if name == "token_embd.weight":
            if not fold_embedding:
                raise HadamardFoldError(
                    "token_embd.weight is not a forward-foldable weight; "
                    "use fold_embedding to fold it as a latent table")
            continue
        if not is_foldable_weight_name(name, arch):
            # norms, biases and other non-matmul weights are safe to leave unrotated:
            # the runtime only applies the activation transform to the weights listed below
            logger.warning("skipping '%s': not on a verified Hadamard-aware matmul path", name)
            continue
        forward_names.append(name)

    if fold_embedding:
        if "token_embd.weight" not in tensors_by_name:
            raise HadamardFoldError("fold_embedding needs a token_embd.weight tensor")
        inverse_names.append("token_embd.weight")
    if not forward_names and not inverse_names:
        raise HadamardFoldError("no tensor matched the selection patterns")

    all_names = forward_names + inverse_names
    widths = sorted({int(tensors_by_name[name].shape[0]) for name in all_names})
    for name in all_names:
        tensor = tensors_by_name[name]
        if tensor.tensor_type not in (
            GGMLQuantizationType.F16, GGMLQuantizationType.F32, GGMLQuantizationType.BF16,
        ):
            raise HadamardFoldError(
                f"tensor '{name}' has type {tensor.tensor_type.name}; only BF16/F16/F32 sources can be folded")
        if len(tensor.shape) < 2:
            raise HadamardFoldError(f"tensor '{name}' has no input dimension to rotate")
        input_dim = tensor.shape[0]
        if input_dim % block_size != 0:
            raise HadamardFoldError(
                f"block size {block_size} does not divide input dimension {input_dim} of '{name}' "
                "(this tool does not pad)")

    signs_table: dict[int, np.ndarray] = {}
    if sign_mode == "explicit":
        if signs_json is not None:
            signs_table = parse_signs_json(Path(signs_json), block_size)
            missing = [w for w in widths if w not in signs_table]
            if missing:
                raise HadamardFoldError(
                    f"sign table has no vector for input width(s) {missing}; "
                    "the runtime requires one per folded input dimension")
        else:
            signs_table = compute_sign_vectors(widths, seed)
    sign_widths = sorted(signs_table)
    sign_values = [int(v) for w in sign_widths for v in signs_table[w]]

    tied_output = bool(inverse_names) and "output.weight" not in tensors_by_name
    version = 2 if tied_output else 1
    if tied_output and not forward_names:
        # the runtime refuses prism.hadamard.weight_names without entries, even for tied output
        raise HadamardFoldError(
            "tied output needs at least one forward-folded weight besides the latent token embedding")

    def folded_data(name: str) -> np.ndarray:
        tensor = tensors_by_name[name]
        signs = signs_table.get(int(tensor.shape[0])) if sign_mode == "explicit" else None
        return fold_tensor(tensor.data, tensor.tensor_type, block_size, signs=signs)

    folded: dict[str, np.ndarray] = {name: folded_data(name) for name in all_names}

    writer = GGUFWriter(output_path, arch=arch, endianess=reader.endianess)
    alignment = reader.get_field(Keys.General.ALIGNMENT)
    if alignment is not None:
        writer.data_alignment = alignment.contents()

    # copy every metadata key; the prism.hadamard.* set goes on top
    for field in reader.fields.values():
        if field.name == Keys.General.ARCHITECTURE or field.name.startswith("GGUF."):
            continue
        val_type = field.types[0]
        sub_type = field.types[-1] if val_type == GGUFValueType.ARRAY else None
        writer.add_key_value(field.name, field.contents(), val_type, sub_type=sub_type)

    writer.add_prism_hadamard_version(version)
    writer.add_prism_hadamard_tied_output(tied_output)
    writer.add_prism_hadamard_block_size(block_size)
    writer.add_prism_hadamard_transform(HADAMARD_TRANSFORM)
    writer.add_prism_hadamard_axis(HADAMARD_AXIS)
    writer.add_prism_hadamard_sign_mode(sign_mode)
    if sign_widths:
        writer.add_prism_hadamard_sign_widths(sign_widths)
        writer.add_prism_hadamard_sign_values(sign_values)
    writer.add_prism_hadamard_weight_names(sorted(forward_names))
    if inverse_names:
        writer.add_prism_hadamard_inverse_weight_names(inverse_names)
    writer.add_prism_hadamard_gdn_v_grouped(gdn_v_grouped)

    for tensor in reader.tensors:
        data = folded[tensor.name] if tensor.name in folded else tensor.data
        writer.add_tensor_info(tensor.name, data.shape, data.dtype, tensor.n_bytes,
                               raw_dtype=tensor.tensor_type)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()
    for tensor in reader.tensors:
        data = folded[tensor.name] if tensor.name in folded else tensor.data
        writer.write_tensor_data(data, tensor_endianess=reader.endianess)
    writer.close()

    logger.info(
        "Hadamard fold: H%d, sign_mode=%s, %d folded weight(s), %d inverse-lookup, tied_output=%s",
        block_size, sign_mode, len(forward_names), len(inverse_names), tied_output)
    return FoldResult(
        weight_names=sorted(forward_names),
        inverse_weight_names=inverse_names,
        sign_widths=sign_widths,
        sign_values=sign_values,
        tied_output=tied_output,
        version=version,
        block_size=block_size,
        sign_mode=sign_mode,
    )
