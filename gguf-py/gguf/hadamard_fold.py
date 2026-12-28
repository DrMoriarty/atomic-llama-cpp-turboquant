from __future__ import annotations

import json
import logging
import math
import os
import re
from pathlib import Path
from typing import Iterable, NamedTuple, Sequence

import numpy as np

from .constants import GGMLQuantizationType, GGUFEndian, GGUFValueType, Keys
from .gguf_reader import GGUFReader, ReaderTensor
from .gguf_writer import GGUFWriter, SHARD_NAME_FORMAT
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


_SHARD_NAME_RE = re.compile(r"^(?P<stem>.+)-(?P<idx>\d{5})-of-(?P<total>\d{5})\.gguf$", re.IGNORECASE)


def _enumerate_split_shards(input_path: Path) -> list[Path]:
    """Return all shard paths for a split first shard, or [input_path] for a single file."""
    match = _SHARD_NAME_RE.match(input_path.name)
    if match is None:
        return [input_path]
    if int(match.group("idx")) != 1:
        raise HadamardFoldError(
            f"{input_path} is not the first shard of the split; pass the ...-00001-of-... shard")
    total = int(match.group("total"))
    if total < 2:
        raise HadamardFoldError(f"{input_path} declares {total} shard(s); split folding needs a multi-shard split")
    shards = [input_path.with_name(SHARD_NAME_FORMAT.format(match.group("stem"), i + 1, total)) for i in range(total)]
    missing = [s for s in shards if not s.exists()]
    if missing:
        raise HadamardFoldError(f"split shard(s) not found: {', '.join(str(s) for s in missing)}")
    return shards


def _split_output_paths(output_path: Path, total: int) -> list[Path]:
    """Derive the output shard names from the output path: a shard-like name donates its stem."""
    match = _SHARD_NAME_RE.match(output_path.name)
    stem = match.group("stem") if match else output_path.stem
    return [output_path.with_name(SHARD_NAME_FORMAT.format(stem, i + 1, total)) for i in range(total)]


def _read_arch(source: Path, reader: GGUFReader) -> str:
    arch_field = reader.get_field(Keys.General.ARCHITECTURE)
    arch = arch_field.contents() if arch_field else ""
    if not isinstance(arch, str) or arch not in SUPPORTED_ARCHS:
        raise HadamardFoldError(
            f"architecture {arch!r} is not verified to apply the Hadamard activation transform "
            f"(supported: {', '.join(sorted(SUPPORTED_ARCHS))})")
    return arch


def _select_fold_targets(
    tensors_by_name: dict[str, ReaderTensor],
    selection: list[tuple[str, re.Pattern[str]]],
    arch: str,
    fold_embedding: bool,
) -> tuple[list[str], list[str]]:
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
    return forward_names, inverse_names


def _validate_fold_targets(
    tensors_by_name: dict[str, ReaderTensor],
    all_names: list[str],
    block_size: int,
) -> list[int]:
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
    return widths


def _build_signs_table(
    widths: list[int], block_size: int, sign_mode: str, seed: int, signs_json: Path | str | None,
) -> dict[int, np.ndarray]:
    signs_table: dict[int, np.ndarray] = {}
    if sign_mode != "explicit":
        return signs_table
    if signs_json is not None:
        signs_table = parse_signs_json(Path(signs_json), block_size)
        missing = [w for w in widths if w not in signs_table]
        if missing:
            raise HadamardFoldError(
                f"sign table has no vector for input width(s) {missing}; "
                "the runtime requires one per folded input dimension")
    else:
        signs_table = compute_sign_vectors(widths, seed)
    return signs_table


def _copy_reader_kv(writer: GGUFWriter, reader: GGUFReader) -> None:
    # copy every metadata key; the arch key is written by the writer itself
    for field in reader.fields.values():
        if field.name == Keys.General.ARCHITECTURE or field.name.startswith("GGUF."):
            continue
        val_type = field.types[0]
        sub_type = field.types[-1] if val_type == GGUFValueType.ARRAY else None
        writer.add_key_value(field.name, field.contents(), val_type, sub_type=sub_type)


def _add_prism_hadamard_kv(
    writer: GGUFWriter,
    version: int,
    tied_output: bool,
    block_size: int,
    sign_mode: str,
    sign_widths: list[int],
    sign_values: list[int],
    forward_names: list[str],
    inverse_names: list[str],
    gdn_v_grouped: bool,
) -> None:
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


def _fold_tensor_bytes_in_place(
    shard: Path, tensor: ReaderTensor, block_size: int, signs: np.ndarray | None,
) -> None:
    """Rewrite a tensor's bytes in place, chunk by chunk; the fold keeps shape, dtype and size."""
    ggml_type = tensor.tensor_type
    input_dim = int(tensor.shape[0])
    if ggml_type == GGMLQuantizationType.F16:
        view_dtype, raw_row = np.float16, input_dim
    elif ggml_type == GGMLQuantizationType.F32:
        view_dtype, raw_row = np.float32, input_dim
    else:
        view_dtype, raw_row = np.uint8, input_dim * 2  # BF16 is stored as raw uint16 bits
    n_rows = int(tensor.n_elements) // input_dim
    chunk_rows = max(1, _FOLD_CHUNK_ELEMS // input_dim)
    with open(shard, "r+b") as f:
        for start in range(0, n_rows, chunk_rows):
            stop = min(start + chunk_rows, n_rows)
            f.seek(tensor.data_offset + start * raw_row)
            raw = np.frombuffer(f.read((stop - start) * raw_row), dtype=np.uint8)
            rows = _tensor_to_f64(raw.view(view_dtype).reshape(stop - start, raw_row), ggml_type)
            folded = _f64_to_tensor(_fold_rows(rows, block_size, signs, inverse=False), ggml_type)
            f.seek(tensor.data_offset + start * raw_row)
            f.write(np.ascontiguousarray(folded).view(np.uint8).reshape(-1).tobytes())


def _close_reader(reader: GGUFReader) -> None:
    mmap = getattr(reader.data, "_mmap", None)
    if mmap is not None:
        mmap.close()


def _rewrite_first_shard(
    shard: Path,
    reader: GGUFReader,
    arch: str,
    folded: dict[str, np.ndarray],
    version: int,
    tied_output: bool,
    block_size: int,
    sign_mode: str,
    sign_widths: list[int],
    sign_values: list[int],
    forward_names: list[str],
    inverse_names: list[str],
    gdn_v_grouped: bool,
) -> None:
    tmp_path = shard.with_name(shard.name + ".fold-tmp")
    writer = GGUFWriter(tmp_path, arch=arch, endianess=reader.endianess)
    alignment = reader.get_field(Keys.General.ALIGNMENT)
    if alignment is not None:
        writer.data_alignment = alignment.contents()
    _copy_reader_kv(writer, reader)
    _add_prism_hadamard_kv(writer, version, tied_output, block_size, sign_mode,
                           sign_widths, sign_values, forward_names, inverse_names, gdn_v_grouped)
    for tensor in reader.tensors:
        data = folded.get(tensor.name, tensor.data)
        writer.add_tensor_info(tensor.name, data.shape, data.dtype, tensor.n_bytes,
                               raw_dtype=tensor.tensor_type)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()
    for tensor in reader.tensors:
        data = folded.get(tensor.name, tensor.data)
        writer.write_tensor_data(data, tensor_endianess=reader.endianess)
    writer.close()
    _close_reader(reader)
    os.replace(tmp_path, shard)


def _scan_split_shards(
    shards: list[Path], readers: list[GGUFReader],
) -> tuple[str, dict[str, ReaderTensor], dict[str, int]]:
    """Shared split prelude: per-shard checks, split.no/count sanity, cross-shard tensor map."""
    # every shard is checked before any of them is touched
    for shard, reader in zip(shards, readers):
        if reader.endianess != GGUFEndian.LITTLE:
            raise HadamardFoldError("only little-endian GGUF files are supported")
        hadamard_keys = [k for k in reader.fields if k.startswith("prism.hadamard.")]
        if hadamard_keys:
            raise HadamardFoldError(
                f"{shard} already has {hadamard_keys[0]!r}; folding a folded model would corrupt it")

    first_reader = readers[0]
    for i, (shard, reader) in enumerate(zip(shards, readers)):
        no_field = reader.get_field(Keys.Split.LLM_KV_SPLIT_NO)
        count_field = reader.get_field(Keys.Split.LLM_KV_SPLIT_COUNT)
        if no_field is not None and int(no_field.contents()) != i:
            raise HadamardFoldError(f"{shard}: split.no is {no_field.contents()!r}, expected {i}")
        if count_field is not None and int(count_field.contents()) != len(shards):
            raise HadamardFoldError(f"{shard}: split.count is {count_field.contents()!r}, expected {len(shards)}")

    arch = _read_arch(shards[0], first_reader)

    tensors_by_name: dict[str, ReaderTensor] = {}
    shard_index: dict[str, int] = {}
    for i, (shard, reader) in enumerate(zip(shards, readers)):
        for tensor in reader.tensors:
            if tensor.name in tensors_by_name:
                raise HadamardFoldError(
                    f"tensor '{tensor.name}' appears in both {shards[shard_index[tensor.name]]} and {shard}")
            tensors_by_name[tensor.name] = tensor
            shard_index[tensor.name] = i
    return arch, tensors_by_name, shard_index


def _fold_gguf_split_in_place(
    input_path: Path,
    patterns: Sequence[str],
    block_size: int,
    sign_mode: str,
    seed: int,
    signs_json: Path | str | None,
    fold_embedding: bool,
    gdn_v_grouped: bool,
) -> FoldResult:
    shards = _enumerate_split_shards(input_path)
    readers = [GGUFReader(s, mode="r") for s in shards]

    first_reader = readers[0]
    if first_reader.tensors:
        raise HadamardFoldError(
            f"in-place folding needs a KV-only first shard, but {shards[0]} holds "
            f"{len(first_reader.tensors)} tensor(s); use the output mode instead")

    arch, tensors_by_name, shard_index = _scan_split_shards(shards, readers)

    selection = parse_selection(patterns, "tensor patterns")
    forward_names, inverse_names = _select_fold_targets(tensors_by_name, selection, arch, fold_embedding)
    all_names = forward_names + inverse_names
    widths = _validate_fold_targets(tensors_by_name, all_names, block_size)
    signs_table = _build_signs_table(widths, block_size, sign_mode, seed, signs_json)
    sign_widths = sorted(signs_table)
    sign_values = [int(v) for w in sign_widths for v in signs_table[w]]

    # the selection spans all shards, so the tied-output decision is made before shard 1 is written
    tied_output = bool(inverse_names) and "output.weight" not in tensors_by_name
    version = 2 if tied_output else 1
    if tied_output and not forward_names:
        # the runtime refuses prism.hadamard.weight_names without entries, even for tied output
        raise HadamardFoldError(
            "tied output needs at least one forward-folded weight besides the latent token embedding")

    folded_shard1: dict[str, np.ndarray] = {}
    for name in all_names:
        tensor = tensors_by_name[name]
        signs = signs_table.get(int(tensor.shape[0])) if sign_mode == "explicit" else None
        if shard_index[name] == 0:
            folded_shard1[name] = fold_tensor(tensor.data, tensor.tensor_type, block_size, signs=signs)
        else:
            _fold_tensor_bytes_in_place(shards[shard_index[name]], tensor, block_size, signs)

    _rewrite_first_shard(shards[0], first_reader, arch, folded_shard1, version, tied_output,
                         block_size, sign_mode, sign_widths, sign_values, forward_names,
                         inverse_names, gdn_v_grouped)

    logger.info(
        "Hadamard fold in place: H%d, sign_mode=%s, %d folded weight(s), %d inverse-lookup, "
        "tied_output=%s, %d shard(s)",
        block_size, sign_mode, len(forward_names), len(inverse_names), tied_output, len(shards))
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


def _fold_gguf_split_out(
    input_path: Path,
    output_path: Path,
    patterns: Sequence[str],
    block_size: int,
    sign_mode: str,
    seed: int,
    signs_json: Path | str | None,
    fold_embedding: bool,
    gdn_v_grouped: bool,
) -> FoldResult:
    """Fold a split into a new split with the same tensor-to-shard layout; only shard 1's KV grows."""
    shards = _enumerate_split_shards(input_path)
    readers = [GGUFReader(s, mode="r") for s in shards]
    out_shards = _split_output_paths(output_path, len(shards))

    overwritten = [dst for src, dst in zip(shards, out_shards) if src == dst]
    if overwritten:
        raise HadamardFoldError(
            f"{overwritten[0]} would overwrite the input shard; use in_place=True to fold without a copy")
    existing = [s for s in out_shards if s.exists()]
    if existing:
        raise HadamardFoldError(f"output shard(s) already exist: {', '.join(str(s) for s in existing)}")

    arch, tensors_by_name, _ = _scan_split_shards(shards, readers)

    selection = parse_selection(patterns, "tensor patterns")
    forward_names, inverse_names = _select_fold_targets(tensors_by_name, selection, arch, fold_embedding)
    all_names = forward_names + inverse_names
    widths = _validate_fold_targets(tensors_by_name, all_names, block_size)
    signs_table = _build_signs_table(widths, block_size, sign_mode, seed, signs_json)
    sign_widths = sorted(signs_table)
    sign_values = [int(v) for w in sign_widths for v in signs_table[w]]

    tied_output = bool(inverse_names) and "output.weight" not in tensors_by_name
    version = 2 if tied_output else 1
    if tied_output and not forward_names:
        # the runtime refuses prism.hadamard.weight_names without entries, even for tied output
        raise HadamardFoldError(
            "tied output needs at least one forward-folded weight besides the latent token embedding")

    folded_names = set(all_names)
    for shard, reader, out_shard in zip(shards, readers, out_shards):
        folded: dict[str, np.ndarray] = {}
        for tensor in reader.tensors:
            if tensor.name in folded_names:
                signs = signs_table.get(int(tensor.shape[0])) if sign_mode == "explicit" else None
                folded[tensor.name] = fold_tensor(tensor.data, tensor.tensor_type, block_size, signs=signs)

        writer = GGUFWriter(out_shard, arch=arch, endianess=reader.endianess)
        alignment = reader.get_field(Keys.General.ALIGNMENT)
        if alignment is not None:
            writer.data_alignment = alignment.contents()
        _copy_reader_kv(writer, reader)
        if out_shard == out_shards[0]:
            _add_prism_hadamard_kv(writer, version, tied_output, block_size, sign_mode,
                                   sign_widths, sign_values, forward_names, inverse_names, gdn_v_grouped)
        for tensor in reader.tensors:
            data = folded.get(tensor.name, tensor.data)
            writer.add_tensor_info(tensor.name, data.shape, data.dtype, tensor.n_bytes,
                                   raw_dtype=tensor.tensor_type)
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_ti_data_to_file()
        for tensor in reader.tensors:
            data = folded.get(tensor.name, tensor.data)
            writer.write_tensor_data(data, tensor_endianess=reader.endianess)
        writer.close()

    logger.info(
        "Hadamard fold: H%d, sign_mode=%s, %d folded weight(s), %d inverse-lookup, "
        "tied_output=%s, %d shard(s) -> %s",
        block_size, sign_mode, len(forward_names), len(inverse_names), tied_output,
        len(shards), out_shards[0])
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


def fold_gguf(
    input_path: Path | str,
    output_path: Path | str | None,
    patterns: Sequence[str],
    block_size: int = DEFAULT_BLOCK_SIZE,
    sign_mode: str = "identity",
    seed: int = 0,
    signs_json: Path | str | None = None,
    fold_embedding: bool = False,
    gdn_v_grouped: bool = False,
    in_place: bool = False,
) -> FoldResult:
    """Fold selected matmul weights of a BF16/F16 GGUF with a block FWHT rotation and write prism.hadamard.* metadata.

    Patterns follow the llama-quantize --tensor-type-file entry format (exact name or regex,
    optionally suffixed with =type which is ignored). The output keeps every other tensor and
    metadata key unchanged, so llama-quantize can quantize it afterwards.

    With in_place=True the input must be the first shard of a split with a KV-only first shard:
    shard 1 is rewritten with the prism.hadamard.* set on top of its existing KV, and the folded
    tensors' bytes are patched in place inside shards 2..N. The fold changes neither shape,
    dtype nor tensor size, so this is byte-safe.

    A split first shard without in_place=True is folded into a new split derived from output_path
    (output-00001-of-NNNNNN.gguf style shards): the input's tensor-to-shard assignment is preserved
    exactly, shard 1 carries the prism.hadamard.* set on top of its copied KV, shards 2..N carry
    the folded tensor data.
    """
    input_path = Path(input_path)
    output_path = Path(output_path) if output_path is not None else None
    if block_size < 1 or (block_size & (block_size - 1)) != 0:
        raise HadamardFoldError(f"block size must be a power of two, got {block_size}")
    if sign_mode not in ("identity", "explicit"):
        raise HadamardFoldError(f"unsupported sign mode: {sign_mode!r}")
    if not patterns:
        raise HadamardFoldError("no tensor selection patterns given")

    if in_place:
        if output_path is not None:
            raise HadamardFoldError("in_place=True writes the input shards directly; output_path must be None")
        return _fold_gguf_split_in_place(
            input_path, patterns, block_size, sign_mode, seed, signs_json, fold_embedding, gdn_v_grouped)

    if output_path is None:
        raise HadamardFoldError("an output path is required when in_place is False")
    if _SHARD_NAME_RE.match(input_path.name) is not None:
        return _fold_gguf_split_out(
            input_path, output_path, patterns, block_size, sign_mode, seed, signs_json,
            fold_embedding, gdn_v_grouped)

    reader = GGUFReader(input_path, mode="r")
    if reader.endianess != GGUFEndian.LITTLE:
        raise HadamardFoldError("only little-endian GGUF files are supported")

    hadamard_keys = [k for k in reader.fields if k.startswith("prism.hadamard.")]
    if hadamard_keys:
        raise HadamardFoldError(
            f"{input_path} already has {hadamard_keys[0]!r}; folding a folded model would corrupt it")

    arch = _read_arch(input_path, reader)

    selection = parse_selection(patterns, "tensor patterns")
    tensors_by_name = {t.name: t for t in reader.tensors}
    forward_names, inverse_names = _select_fold_targets(tensors_by_name, selection, arch, fold_embedding)
    all_names = forward_names + inverse_names
    widths = _validate_fold_targets(tensors_by_name, all_names, block_size)
    signs_table = _build_signs_table(widths, block_size, sign_mode, seed, signs_json)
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
    _copy_reader_kv(writer, reader)
    _add_prism_hadamard_kv(writer, version, tied_output, block_size, sign_mode,
                           sign_widths, sign_values, forward_names, inverse_names, gdn_v_grouped)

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
