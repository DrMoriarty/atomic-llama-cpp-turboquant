#!/usr/bin/env python3

# Test gguf_tensor_swap: build small synthetic GGUF files, swap selected
# tensors between them and verify the raw bytes and types in the output.

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

# Necessary to load the local gguf package
if "NO_LOCAL_GGUF" not in os.environ and (Path(__file__).parent.parent.parent / 'gguf-py').exists():
    sys.path.insert(0, str(Path(__file__).parent.parent))

import gguf
from gguf.constants import GGMLQuantizationType
from gguf.quants import quant_shape_to_byte_shape

_SCRIPT = Path(__file__).parent.parent / 'gguf' / 'scripts' / 'gguf_tensor_swap.py'
_spec = importlib.util.spec_from_file_location('gguf_tensor_swap', _SCRIPT)
gguf_tensor_swap = importlib.util.module_from_spec(_spec)
assert _spec.loader is not None
_spec.loader.exec_module(gguf_tensor_swap)


# Enough elements to hold whole blocks of both Q8_0 and Q4_K
N_ELEMENTS = 512
BLOCK_SIZES = {GGMLQuantizationType.Q8_0: 32, GGMLQuantizationType.Q4_K: 256, GGMLQuantizationType.Q6_K: 256}


def make_raw(n_elements: int, quant_type: GGMLQuantizationType, seed: int) -> np.ndarray:
    # Deterministic pseudo-random packed bytes, content is not required to be valid quant data
    block_size, type_size = gguf.constants.GGML_QUANT_SIZES[quant_type]
    n_bytes = n_elements * type_size // block_size
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, size=n_bytes, dtype=np.uint8)


def write_gguf(path: Path, arch: str, tensors: list[tuple[str, GGMLQuantizationType, int, int]]) -> None:
    # tensors: (name, ggml type, element count, seed)
    writer = gguf.GGUFWriter(path, arch=arch)
    for name, qtype, n_elements, seed in tensors:
        raw = make_raw(n_elements, qtype, seed)
        byte_shape = quant_shape_to_byte_shape((n_elements,), qtype)
        writer.add_tensor(name, raw, raw_shape=byte_shape, raw_dtype=qtype)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def tensor_bytes(reader: gguf.GGUFReader, name: str) -> tuple[GGMLQuantizationType, bytes]:
    for tensor in reader.tensors:
        if tensor.name == name:
            return tensor.tensor_type, tensor.data.tobytes()
    raise KeyError(name)


def make_base_alt(tmp_path: Path, swap_types: bool = True) -> tuple[Path, Path, gguf.GGUFReader, gguf.GGUFReader]:
    type_a_base = GGMLQuantizationType.Q8_0
    type_a_alt = GGMLQuantizationType.Q4_K if swap_types else GGMLQuantizationType.Q8_0
    type_b_base = GGMLQuantizationType.Q4_K
    type_b_alt = GGMLQuantizationType.Q8_0 if swap_types else GGMLQuantizationType.Q4_K

    base_path = tmp_path / 'base.gguf'
    alt_path = tmp_path / 'alt.gguf'
    write_gguf(base_path, 'test', [
        ('A', type_a_base, N_ELEMENTS, 11),
        ('B', type_b_base, N_ELEMENTS, 22),
    ])
    write_gguf(alt_path, 'test', [
        ('A', type_a_alt, N_ELEMENTS, 33),
        ('B', type_b_alt, N_ELEMENTS, 44),
    ])
    return base_path, alt_path, gguf.GGUFReader(base_path, 'r'), gguf.GGUFReader(alt_path, 'r')


def test_swap_single_tensor(tmp_path: Path) -> None:
    base_path, alt_path, base_reader, alt_reader = make_base_alt(tmp_path)
    out_path = tmp_path / 'out.gguf'

    swapped = gguf_tensor_swap.swap_tensors(base_path, alt_path, out_path, ['A'])
    assert swapped == ['A']

    out_reader = gguf.GGUFReader(out_path, 'r')
    assert [t.name for t in out_reader.tensors] == ['A', 'B']

    out_a_type, out_a_bytes = tensor_bytes(out_reader, 'A')
    out_b_type, out_b_bytes = tensor_bytes(out_reader, 'B')

    assert out_a_type == GGMLQuantizationType.Q4_K
    assert out_a_bytes == tensor_bytes(alt_reader, 'A')[1]
    assert out_a_bytes != tensor_bytes(base_reader, 'A')[1]

    assert out_b_type == GGMLQuantizationType.Q4_K
    assert out_b_bytes == tensor_bytes(base_reader, 'B')[1]
    assert out_b_bytes != tensor_bytes(alt_reader, 'B')[1]

    arch = out_reader.get_field(gguf.Keys.General.ARCHITECTURE)
    assert arch is not None and arch.contents() == 'test'


def test_swap_regex_and_invert(tmp_path: Path) -> None:
    base_path = tmp_path / 'base.gguf'
    alt_path = tmp_path / 'alt.gguf'
    write_gguf(base_path, 'test', [
        ('blk.0.attn_q', GGMLQuantizationType.Q8_0, N_ELEMENTS, 1),
        ('blk.0.attn_k', GGMLQuantizationType.Q8_0, N_ELEMENTS, 2),
        ('blk.1.attn_q', GGMLQuantizationType.Q4_K, N_ELEMENTS, 3),
    ])
    write_gguf(alt_path, 'test', [
        ('blk.0.attn_q', GGMLQuantizationType.Q8_0, N_ELEMENTS, 5),
        ('blk.0.attn_k', GGMLQuantizationType.Q8_0, N_ELEMENTS, 6),
        ('blk.1.attn_q', GGMLQuantizationType.Q4_K, N_ELEMENTS, 7),
    ])
    out_path = tmp_path / 'out.gguf'

    swapped = gguf_tensor_swap.swap_tensors(base_path, alt_path, out_path, [r'blk\.[0-9]+\.attn_q'])
    assert swapped == ['blk.0.attn_q', 'blk.1.attn_q']

    out_reader = gguf.GGUFReader(out_path, 'r')
    _, out_q0 = tensor_bytes(out_reader, 'blk.0.attn_q')
    _, out_k0 = tensor_bytes(out_reader, 'blk.0.attn_k')
    _, alt_q0 = tensor_bytes(gguf.GGUFReader(alt_path, 'r'), 'blk.0.attn_q')
    _, base_k0 = tensor_bytes(gguf.GGUFReader(base_path, 'r'), 'blk.0.attn_k')
    assert out_q0 == alt_q0
    assert out_k0 == base_k0

    out_path_invert = tmp_path / 'out_invert.gguf'
    swapped = gguf_tensor_swap.swap_tensors(base_path, alt_path, out_path_invert, [r'blk\.[0-9]+\.attn_q'], invert=True)
    assert swapped == ['blk.0.attn_k']

    out_reader = gguf.GGUFReader(out_path_invert, 'r')
    _, out_q0 = tensor_bytes(out_reader, 'blk.0.attn_q')
    _, out_k0 = tensor_bytes(out_reader, 'blk.0.attn_k')
    _, base_q0 = tensor_bytes(gguf.GGUFReader(base_path, 'r'), 'blk.0.attn_q')
    _, alt_k0 = tensor_bytes(gguf.GGUFReader(alt_path, 'r'), 'blk.0.attn_k')
    assert out_q0 == base_q0
    assert out_k0 == alt_k0


def test_weight_suffix_and_no_overmatch(tmp_path: Path) -> None:
    # 'blk.[0-9]+.attn_q' must match 'blk.0.attn_q.weight' but not 'blk.0.attn_qkv.weight'
    base_path = tmp_path / 'base.gguf'
    alt_path = tmp_path / 'alt.gguf'
    write_gguf(base_path, 'test', [
        ('blk.0.attn_q.weight', GGMLQuantizationType.Q8_0, N_ELEMENTS, 1),
        ('blk.0.attn_qkv.weight', GGMLQuantizationType.Q8_0, N_ELEMENTS, 2),
    ])
    write_gguf(alt_path, 'test', [
        ('blk.0.attn_q.weight', GGMLQuantizationType.Q4_K, N_ELEMENTS, 3),
        ('blk.0.attn_qkv.weight', GGMLQuantizationType.Q4_K, N_ELEMENTS, 4),
    ])
    out_path = tmp_path / 'out.gguf'

    swapped = gguf_tensor_swap.swap_tensors(base_path, alt_path, out_path, [r'blk\.[0-9]+\.attn_q'])
    assert swapped == ['blk.0.attn_q.weight']

    out_reader = gguf.GGUFReader(out_path, 'r')
    out_type_q, out_q = tensor_bytes(out_reader, 'blk.0.attn_q.weight')
    _, out_qkv = tensor_bytes(out_reader, 'blk.0.attn_qkv.weight')
    _, alt_q = tensor_bytes(gguf.GGUFReader(alt_path, 'r'), 'blk.0.attn_q.weight')
    _, base_qkv = tensor_bytes(gguf.GGUFReader(base_path, 'r'), 'blk.0.attn_qkv.weight')
    assert out_type_q == GGMLQuantizationType.Q4_K
    assert out_q == alt_q
    assert out_qkv == base_qkv


def test_missing_tensor_raises(tmp_path: Path) -> None:
    # Tensor present in base but absent in alt: must fail loudly
    base_path = tmp_path / 'base.gguf'
    alt_path = tmp_path / 'alt.gguf'
    write_gguf(base_path, 'test', [
        ('A', GGMLQuantizationType.Q8_0, N_ELEMENTS, 11),
        ('C', GGMLQuantizationType.Q4_K, N_ELEMENTS, 77),
    ])
    write_gguf(alt_path, 'test', [('A', GGMLQuantizationType.Q8_0, N_ELEMENTS, 33)])

    out_path = tmp_path / 'out.gguf'
    try:
        gguf_tensor_swap.swap_tensors(base_path, alt_path, out_path, ['C'])
    except ValueError as e:
        assert 'not found' in str(e)
    else:
        raise AssertionError('expected ValueError for missing tensor')

    # A pattern matching nothing at all is an error too
    try:
        gguf_tensor_swap.swap_tensors(base_path, alt_path, out_path, ['Z'])
    except ValueError as e:
        assert 'No tensors match' in str(e)
    else:
        raise AssertionError('expected ValueError for no matching tensors')


def test_shape_mismatch_raises(tmp_path: Path) -> None:
    # Same tensor name and type, but different shape: must fail loudly
    base_path, alt_path, _, _ = make_base_alt(tmp_path)
    write_gguf(tmp_path / 'alt_short.gguf', 'test', [('A', GGMLQuantizationType.Q8_0, N_ELEMENTS // 2, 66)])

    out_path = tmp_path / 'out.gguf'
    try:
        gguf_tensor_swap.swap_tensors(base_path, tmp_path / 'alt_short.gguf', out_path, ['A'])
    except ValueError as e:
        assert 'shape mismatch' in str(e)
    else:
        raise AssertionError('expected ValueError for mismatched tensor shape')


def test_cli(tmp_path: Path) -> None:
    base_path, alt_path, _, _ = make_base_alt(tmp_path)
    out_path = tmp_path / 'out_cli.gguf'

    script = _SCRIPT
    result = subprocess.run(
        [sys.executable, str(script), str(base_path), str(alt_path), str(out_path), '--tensors', 'A'],
        capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr

    out_reader = gguf.GGUFReader(out_path, 'r')
    assert tensor_bytes(out_reader, 'A')[0] == GGMLQuantizationType.Q4_K
    assert tensor_bytes(out_reader, 'B')[0] == GGMLQuantizationType.Q4_K

    bad = subprocess.run(
        [sys.executable, str(script), str(base_path), str(alt_path), str(out_path), '--tensors', 'C'],
        capture_output=True, text=True,
    )
    assert bad.returncode != 0
