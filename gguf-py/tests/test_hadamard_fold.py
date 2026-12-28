import json
import hashlib
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from gguf import GGUFReader, GGUFWriter, GGMLQuantizationType, GGUFValueType
from gguf.hadamard_fold import (
    DEFAULT_BLOCK_SIZE,
    HADAMARD_AXIS,
    HADAMARD_TRANSFORM,
    HadamardFoldError,
    _fold_rows,
    fold_gguf,
    fold_tensor,
    fwht,
    hadamard_matrix,
    is_foldable_weight_name,
    parse_selection,
    parse_signs_json,
    compute_sign_vectors,
    unfold_tensor,
    _tensor_to_f64,
)


def f32_to_bf16(x: np.ndarray) -> np.ndarray:
    u32 = x.astype(np.float32).view(np.uint32)
    rounded = u32 + np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    bits = (rounded & np.uint32(0xFFFF0000)) >> np.uint32(16)
    return bits.astype(np.uint16).view(np.uint8).reshape(x.shape[:-1] + (x.shape[-1] * 2,))


def test_fwht_matches_runtime_hadamard_matrix():
    # the runtime builds H[row, col] = +/- 1/sqrt(n) with parity(row & col)
    n = 128
    v = np.random.default_rng(42).standard_normal(n)
    transformed = fwht(v.reshape(1, n).astype(np.float64))[0] / np.sqrt(n)
    reference = hadamard_matrix(n) @ v
    np.testing.assert_allclose(transformed, reference, rtol=0, atol=1e-12)


def test_fwht_is_unnormalized_involution():
    # the unnormalized butterfly squares to n * I; the normalized H (scaled by 1/sqrt(n)) is the involution
    v = np.random.default_rng(1).standard_normal((3, 64))
    np.testing.assert_allclose(fwht(fwht(v)), 64 * v, rtol=0, atol=1e-9)


@pytest.mark.parametrize("ggml_type", [GGMLQuantizationType.F16, GGMLQuantizationType.F32])
def test_fold_unfold_roundtrip_exact(ggml_type):
    # the f64 transform pair itself must be exact up to f64 epsilon
    data = (np.random.default_rng(7).standard_normal((48, 1024)) * 0.02).astype(
        np.float16 if ggml_type == GGMLQuantizationType.F16 else np.float32)
    rows = data.astype(np.float64)
    folded = _fold_rows(rows, DEFAULT_BLOCK_SIZE, None, inverse=False)
    restored = _fold_rows(folded, DEFAULT_BLOCK_SIZE, None, inverse=True)
    np.testing.assert_allclose(restored, rows, rtol=0, atol=1e-12)


@pytest.mark.parametrize("ggml_type", [GGMLQuantizationType.F16, GGMLQuantizationType.F32])
def test_fold_unfold_storage_roundtrip_f16_precision(ggml_type):
    # storing the folded values in the source dtype rounds them; the unfold must still
    # restore the matrix to (a few ulps of) the source precision
    data = (np.random.default_rng(7).standard_normal((48, 1024)) * 0.02).astype(
        np.float16 if ggml_type == GGMLQuantizationType.F16 else np.float32)
    folded = fold_tensor(data, ggml_type, DEFAULT_BLOCK_SIZE)
    restored = unfold_tensor(folded, ggml_type, DEFAULT_BLOCK_SIZE)
    if ggml_type == GGMLQuantizationType.F16:
        np.testing.assert_allclose(restored, data, rtol=1e-3, atol=1.5e-4)
    else:
        np.testing.assert_allclose(restored, data, rtol=1e-6, atol=1e-8)


def test_fold_unfold_roundtrip_bf16_exact():
    f32 = (np.random.default_rng(9).standard_normal((16, 512)) * 0.05)
    data = f32_to_bf16(f32)
    folded = fold_tensor(data, GGMLQuantizationType.BF16, 512)
    assert folded.dtype == np.uint8 and folded.shape == data.shape
    restored = unfold_tensor(folded, GGMLQuantizationType.BF16, 512)
    src = _tensor_to_f64(data, GGMLQuantizationType.BF16)
    dst = _tensor_to_f64(restored, GGMLQuantizationType.BF16)
    np.testing.assert_allclose(dst, src, rtol=1e-2, atol=1e-3)


def test_fold_unfold_roundtrip_with_signs():
    signs = compute_sign_vectors([1024], seed=3)[1024]
    data = (np.random.default_rng(5).standard_normal((8, 1024)) * 0.1).astype(np.float32)
    folded = fold_tensor(data, GGMLQuantizationType.F32, 512, signs=signs)
    restored = unfold_tensor(folded, GGMLQuantizationType.F32, 512, signs=signs)
    np.testing.assert_allclose(restored, data, rtol=1e-6, atol=1e-8)


def test_fold_matches_weight_times_hadamard():
    # W_f = W * D * H along the input axis: every row is FWHT(signs * row) / sqrt(n)
    block = 256
    data = np.random.default_rng(11).standard_normal((6, 512)).astype(np.float32)
    signs = compute_sign_vectors([512], seed=4)[512]
    folded = fold_tensor(data, GGMLQuantizationType.F32, block, signs=signs)
    h = hadamard_matrix(block)
    for r in range(data.shape[0]):
        for start in range(0, 512, block):
            row = data[r, start:start + block] * signs[start:start + block]
            np.testing.assert_allclose(folded[r, start:start + block], row @ h, rtol=1e-6, atol=1e-9)


def test_block_size_must_divide_input_dimension():
    data = np.zeros((4, 300), dtype=np.float32)
    with pytest.raises(HadamardFoldError, match="does not divide input dimension 300"):
        fold_tensor(data, GGMLQuantizationType.F32, 512)
    with pytest.raises(HadamardFoldError, match="power of two"):
        fold_tensor(np.zeros((4, 300), dtype=np.float32), GGMLQuantizationType.F32, 300)


def test_fold_tensor_rejects_bad_signs():
    data = np.zeros((2, 512), dtype=np.float32)
    with pytest.raises(HadamardFoldError, match="does not match input dimension"):
        fold_tensor(data, GGMLQuantizationType.F32, 512, signs=np.ones(256))
    with pytest.raises(HadamardFoldError, match="must be \\+/-1"):
        fold_tensor(data, GGMLQuantizationType.F32, 512, signs=np.full(512, 2))


def test_compute_sign_vectors_deterministic_and_valid():
    a = compute_sign_vectors([512, 1024], seed=17)
    b = compute_sign_vectors([1024, 512], seed=17)
    assert sorted(a) == [512, 1024]
    for width in a:
        assert a[width].shape == (width,)
        assert set(np.unique(a[width])).issubset({-1, 1})
        np.testing.assert_array_equal(a[width], b[width])


def test_parse_signs_json_validation(tmp_path):
    path = tmp_path / "signs.json"
    path.write_text('{"512": [1, -1]}')
    with pytest.raises(HadamardFoldError, match="wrong length"):
        parse_signs_json(path, 512)
    path.write_text('{"300": %s}' % json.dumps([1, -1] * 150))
    with pytest.raises(HadamardFoldError, match="multiple of block size"):
        parse_signs_json(path, 512)
    path.write_text('{"512": %s}' % json.dumps([0, -1] + [1] * 510))
    with pytest.raises(HadamardFoldError, match="must be \\+/-1"):
        parse_signs_json(path, 512)
    path.write_text('{"512": %s}' % json.dumps([1, -1] * 256))
    table = parse_signs_json(path, 512)
    assert sorted(table) == [512]


def test_parse_selection_entry_format():
    parsed = parse_selection(["blk\\.\\d+\\.ffn_down\\.weight", "output.weight=ptq1_0"], "test")
    assert [p for p, _ in parsed] == ["blk\\.\\d+\\.ffn_down\\.weight", "output.weight"]
    assert parsed[0][1].search("blk.3.ffn_down.weight")
    assert not parsed[0][1].search("blk.3.ffn_up.weight")
    assert parsed[1][1].search("output.weight")
    with pytest.raises(HadamardFoldError, match="invalid tensor pattern"):
        parse_selection(["([bad"], "test")


@pytest.mark.parametrize("name,expected", [
    ("output.weight", True),
    ("blk.0.attn_q.weight", True),
    ("blk.12.ffn_gate_up_exps.weight", True),
    ("blk.3.ssm_out.weight", True),
    ("blk.3.shortconv.in_proj.weight", True),
    ("blk.0.attn_q.bias", False),
    ("token_embd.weight", False),
    ("blk.0.attention.wq.weight", False),
    ("blk.x.attn_q.weight", False),
    ("blk.0.attn_q_norm.weight", False),
    ("fc.weight", False),
])
def test_is_foldable_weight_name(name, expected):
    assert is_foldable_weight_name(name, "llama") is expected
    assert is_foldable_weight_name(name, "dflash") is (expected or name == "fc.weight")
    assert is_foldable_weight_name(name, "flint") is expected


def make_test_gguf(path, arch="llama"):
    writer = GGUFWriter(path, arch)
    writer.add_uint32("llama.context_length", 512)
    writer.add_string("general.name", "hadamard-fold-test")
    rng = np.random.default_rng(23)
    tensors = {
        "token_embd.weight": (rng.standard_normal((64, 512)) * 0.05).astype(np.float16),
        "blk.0.attn_q.weight": (rng.standard_normal((256, 512)) * 0.05).astype(np.float16),
        "blk.0.attn_q.bias": (rng.standard_normal(256) * 0.01).astype(np.float16),
        "blk.0.attn_q_norm.weight": (rng.standard_normal(256) * 0.01).astype(np.float16),
        "blk.0.ffn_down.weight": (rng.standard_normal((512, 256)) * 0.05).astype(np.float16),
        "output.weight": (rng.standard_normal((64, 256)) * 0.05).astype(np.float16),
    }
    for name, data in tensors.items():
        writer.add_tensor(name, data)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return tensors


def test_fold_gguf_metadata_and_values(tmp_path):
    src = tmp_path / "src.gguf"
    src_tensors = make_test_gguf(src)
    out = tmp_path / "folded.gguf"

    result = fold_gguf(src, out, ["blk\\.0\\.(attn_q|ffn_down)\\.weight", "output.weight"],
                       block_size=256)
    assert result.version == 1 and not result.tied_output
    assert result.weight_names == ["blk.0.attn_q.weight", "blk.0.ffn_down.weight", "output.weight"]
    assert result.inverse_weight_names == [] and result.sign_mode == "identity"

    reader = GGUFReader(out)
    fields = {k: f for k, f in reader.fields.items() if k.startswith("prism.hadamard.")}

    def kv(key):
        return fields[key].contents()

    assert fields["prism.hadamard.version"].types == [GGUFValueType.UINT32]
    assert kv("prism.hadamard.version") == 1
    assert kv("prism.hadamard.tied_output") is False
    assert kv("prism.hadamard.block_size") == 256
    assert kv("prism.hadamard.transform") == HADAMARD_TRANSFORM
    assert kv("prism.hadamard.axis") == HADAMARD_AXIS
    assert kv("prism.hadamard.sign_mode") == "identity"
    assert kv("prism.hadamard.weight_names") == [
        "blk.0.attn_q.weight", "blk.0.ffn_down.weight", "output.weight"]
    assert "prism.hadamard.sign_widths" not in fields
    assert "prism.hadamard.sign_values" not in fields
    assert "prism.hadamard.inverse_weight_names" not in fields
    assert kv("prism.hadamard.gdn_v_grouped") is False

    # folded tensors match a direct fold of the source data, the rest are byte-identical
    tensors = {t.name: t for t in reader.tensors}
    for name in result.weight_names:
        expected = fold_tensor(src_tensors[name], GGMLQuantizationType.F16, 256)
        np.testing.assert_array_equal(tensors[name].data, expected)
    np.testing.assert_array_equal(tensors["blk.0.attn_q.bias"].data, src_tensors["blk.0.attn_q.bias"])
    np.testing.assert_array_equal(tensors["token_embd.weight"].data, src_tensors["token_embd.weight"])

    # the fold of a stored GGUF also unfolds to source precision
    for name in result.weight_names:
        restored = unfold_tensor(tensors[name].data, GGMLQuantizationType.F16, 256)
        np.testing.assert_allclose(restored, src_tensors[name], rtol=1e-3, atol=1.5e-4)

    # refolding a folded model must be refused
    with pytest.raises(HadamardFoldError, match="already has"):
        fold_gguf(out, tmp_path / "twice.gguf", ["blk\\.0\\."], block_size=256)


def test_fold_gguf_explicit_signs_and_embedding(tmp_path):
    src = tmp_path / "src.gguf"
    src_tensors = make_test_gguf(src)
    out = tmp_path / "folded.gguf"

    result = fold_gguf(
        src, out, ["blk\\.0\\.(attn_q|ffn_down)\\.weight", "token_embd.weight"],
        block_size=256, sign_mode="explicit", seed=5, fold_embedding=True)
    # output.weight is present, so the latent embedding keeps version 1 and no tied output
    assert result.version == 1 and not result.tied_output
    assert result.weight_names == ["blk.0.attn_q.weight", "blk.0.ffn_down.weight"]
    assert result.inverse_weight_names == ["token_embd.weight"]
    assert sorted(result.sign_widths) == [256, 512]

    reader = GGUFReader(out)
    fields = {k: f for k, f in reader.fields.items() if k.startswith("prism.hadamard.")}
    widths = fields["prism.hadamard.sign_widths"].contents()
    values = fields["prism.hadamard.sign_values"].contents()
    # runtime contract: widths are multiples of block_size, values are +/-1 concatenated without gaps
    assert widths == [256, 512]
    assert len(values) == sum(widths)
    assert all(v in (1, -1) for v in values)
    expected = compute_sign_vectors([256, 512], seed=5)
    assert values == [int(v) for w in widths for v in expected[w]]

    tensors = {t.name: t for t in reader.tensors}
    expected_embd = fold_tensor(
        src_tensors["token_embd.weight"], GGMLQuantizationType.F16, 256, signs=expected[512])
    np.testing.assert_array_equal(tensors["token_embd.weight"].data, expected_embd)
    expected_q = fold_tensor(
        src_tensors["blk.0.attn_q.weight"], GGMLQuantizationType.F16, 256, signs=expected[512])
    np.testing.assert_array_equal(tensors["blk.0.attn_q.weight"].data, expected_q)


def test_fold_gguf_tied_output(tmp_path):
    src = tmp_path / "src.gguf"
    writer = GGUFWriter(src, "llama")
    embd = (np.random.default_rng(31).standard_normal((64, 256)) * 0.05).astype(np.float16)
    writer.add_tensor("token_embd.weight", embd)
    writer.add_tensor("blk.0.attn_q.weight", (np.random.default_rng(32).standard_normal((256, 256)) * 0.05).astype(np.float16))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    out = tmp_path / "folded.gguf"
    result = fold_gguf(src, out, ["token_embd.weight", "blk\\.0\\.attn_q\\.weight"],
                       block_size=256, fold_embedding=True)
    assert result.version == 2 and result.tied_output
    assert result.weight_names == ["blk.0.attn_q.weight"]
    assert result.inverse_weight_names == ["token_embd.weight"]

    reader = GGUFReader(out)
    fields = {k: f for k, f in reader.fields.items() if k.startswith("prism.hadamard.")}
    assert fields["prism.hadamard.version"].contents() == 2
    assert fields["prism.hadamard.tied_output"].contents() is True
    assert fields["prism.hadamard.weight_names"].contents() == ["blk.0.attn_q.weight"]
    assert fields["prism.hadamard.inverse_weight_names"].contents() == ["token_embd.weight"]


def test_fold_gguf_error_paths(tmp_path):
    src = tmp_path / "src.gguf"
    make_test_gguf(src)
    out = tmp_path / "folded.gguf"

    # non-foldable matches (norms, biases) are skipped; a pattern matching only those errors out
    with pytest.raises(HadamardFoldError, match="no tensor matched"):
        fold_gguf(src, out, ["blk\\.0\\.(attn_q_norm|attn_q)\\.bias"], block_size=256)
    # token_embd needs fold_embedding
    with pytest.raises(HadamardFoldError, match="fold_embedding"):
        fold_gguf(src, out, ["token_embd.weight"], block_size=256)
    # block size must divide every selected input dimension
    with pytest.raises(HadamardFoldError, match="does not divide input dimension 256"):
        fold_gguf(src, out, ["token_embd.weight", "output.weight"], block_size=512, fold_embedding=True)
    # unsupported architecture
    src_qwen = tmp_path / "qwen.gguf"
    writer = GGUFWriter(src_qwen, "gpt2")
    writer.add_tensor("blk.0.attn_q.weight", np.zeros((4, 512), dtype=np.float16))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    with pytest.raises(HadamardFoldError, match="not verified"):
        fold_gguf(src_qwen, out, ["blk\\.0\\."], block_size=256)
    # empty selection
    with pytest.raises(HadamardFoldError, match="no tensor matched"):
        fold_gguf(src, out, ["nothing\\.matches"], block_size=256)


def test_fold_gguf_explicit_signs_missing_width(tmp_path):
    src = tmp_path / "src.gguf"
    make_test_gguf(src)
    out = tmp_path / "folded.gguf"
    signs = tmp_path / "signs.json"
    signs.write_text('{"512": %s}' % json.dumps([1, -1] * 256))
    with pytest.raises(HadamardFoldError, match="has no vector for input width"):
        fold_gguf(src, out, ["blk\\.0\\.(attn_q|ffn_down)\\.weight"], block_size=256,
                  sign_mode="explicit", signs_json=signs)


FOLD_SCRIPT = Path(__file__).parent.parent / "gguf" / "scripts" / "gguf_hadamard_fold.py"


def make_split_tensors() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(77)
    return {
        "blk.0.attn_q.weight": f32_to_bf16(rng.standard_normal((256, 512)) * 0.05),
        "blk.0.ffn_gate_exps.weight": f32_to_bf16(rng.standard_normal((128, 512)) * 0.05),
        "blk.0.ffn_down_exps.weight": f32_to_bf16(rng.standard_normal((512, 256)) * 0.05),
        "blk.0.attn_q_norm.weight": f32_to_bf16(rng.standard_normal(256) * 0.01),
    }


def make_split_gguf(tmp_path: Path, tensors: dict[str, np.ndarray], stem: str = "split-model",
                    n_shards: int = 3) -> list[Path]:
    """A split like llama-quantize --keep-split makes: shard 1 KV-only, shards 2..N with the tensors."""
    shard_names = [f"{stem}-{i + 1:05d}-of-{n_shards:05d}.gguf" for i in range(n_shards)]
    shards = [tmp_path / name for name in shard_names]
    per_shard: list[dict[str, np.ndarray]] = [{} for _ in range(n_shards)]
    for i, (name, data) in enumerate(tensors.items()):
        per_shard[1 + i % (n_shards - 1)][name] = data

    writer = GGUFWriter(shards[0], "flint")
    writer.add_uint16("split.no", 0)
    writer.add_uint16("split.count", n_shards)
    writer.add_int32("split.tensors.count", len(tensors))
    writer.add_string("general.name", "hadamard-fold-split-test")
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    for i in range(1, n_shards):
        writer = GGUFWriter(shards[i], "flint")
        writer.add_uint16("split.no", i)
        writer.add_uint16("split.count", n_shards)
        writer.add_int32("split.tensors.count", len(tensors))
        for name, data in per_shard[i].items():
            writer.add_tensor(name, data, raw_dtype=GGMLQuantizationType.BF16)
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()
    return shards


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_split_in_place_matches_single_file_fold(tmp_path):
    tensors = make_split_tensors()
    shards = make_split_gguf(tmp_path, tensors)

    # reference: the same tensors folded through the single-file path
    single = tmp_path / "single.gguf"
    writer = GGUFWriter(single, "flint")
    for name, data in tensors.items():
        writer.add_tensor(name, data, raw_dtype=GGMLQuantizationType.BF16)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    reference = fold_gguf(single, tmp_path / "single-folded.gguf",
                          ["blk\\.0\\.(attn_q|ffn_(gate|down)_exps)\\.weight"], block_size=256)

    result = fold_gguf(shards[0], None, ["blk\\.0\\.(attn_q|ffn_(gate|down)_exps)\\.weight"],
                       block_size=256, in_place=True)
    assert result.weight_names == reference.weight_names
    assert result.inverse_weight_names == reference.inverse_weight_names
    assert result.version == reference.version and not result.tied_output
    assert result.block_size == reference.block_size and result.sign_mode == reference.sign_mode

    # shard 1: KV-only, full prism.hadamard.* set on top of the existing KV
    reader1 = GGUFReader(shards[0])
    assert reader1.get_field("GGUF.tensor_count").contents() == 0
    fields = {k: f.contents() for k, f in reader1.fields.items()}
    assert fields["prism.hadamard.version"] == 1
    assert fields["prism.hadamard.tied_output"] is False
    assert fields["prism.hadamard.block_size"] == 256
    assert fields["prism.hadamard.transform"] == HADAMARD_TRANSFORM
    assert fields["prism.hadamard.axis"] == HADAMARD_AXIS
    assert fields["prism.hadamard.sign_mode"] == "identity"
    assert fields["prism.hadamard.weight_names"] == [
        "blk.0.attn_q.weight", "blk.0.ffn_down_exps.weight", "blk.0.ffn_gate_exps.weight"]
    assert fields["prism.hadamard.gdn_v_grouped"] is False
    assert "prism.hadamard.sign_widths" not in fields
    assert "prism.hadamard.inverse_weight_names" not in fields
    assert fields["split.no"] == 0 and fields["split.count"] == 3 and fields["split.tensors.count"] == 4
    assert fields["general.name"] == "hadamard-fold-split-test"

    # folded tensor bytes in shards 2..3 match the single-file fold element-wise
    folded_split: dict[str, np.ndarray] = {}
    for shard in shards[1:]:
        for tensor in GGUFReader(shard).tensors:
            folded_split[tensor.name] = tensor.data
    folded_single = {t.name: t.data for t in GGUFReader(tmp_path / "single-folded.gguf").tensors}
    assert sorted(folded_split) == sorted(folded_single)
    for name in folded_split:
        np.testing.assert_array_equal(folded_split[name], folded_single[name])

    # the norm tensor must be untouched
    np.testing.assert_array_equal(folded_split["blk.0.attn_q_norm.weight"], tensors["blk.0.attn_q_norm.weight"])


def test_split_in_place_refold_refused_and_files_unchanged(tmp_path):
    tensors = make_split_tensors()
    shards = make_split_gguf(tmp_path, tensors, stem="first")
    fold_gguf(shards[0], None, ["blk\\.0\\.(attn_q|ffn_(gate|down)_exps)\\.weight"],
              block_size=256, in_place=True)
    hashes = [file_hash(s) for s in shards]

    with pytest.raises(HadamardFoldError, match="already has"):
        fold_gguf(shards[0], None, ["blk\\.0\\."], block_size=256, in_place=True)
    assert [file_hash(s) for s in shards] == hashes

    # non-matching patterns still fail, and no shard is touched
    fresh = make_split_gguf(tmp_path, tensors, stem="second")
    hashes = [file_hash(s) for s in fresh]
    with pytest.raises(HadamardFoldError, match="no tensor matched"):
        fold_gguf(fresh[0], None, ["nothing\\.matches"], block_size=256, in_place=True)
    assert [file_hash(s) for s in fresh] == hashes


def test_split_in_place_tied_output_across_shards(tmp_path):
    tensors = make_split_tensors()
    tensors["token_embd.weight"] = f32_to_bf16(np.random.default_rng(78).standard_normal((64, 512)) * 0.05)
    shards = make_split_gguf(tmp_path, tensors)

    result = fold_gguf(shards[0], None, ["blk\\.0\\.attn_q\\.weight", "token_embd.weight"],
                       block_size=256, fold_embedding=True, in_place=True)
    # output.weight exists in no shard, so the latent embedding is a tied inverse lookup
    assert result.version == 2 and result.tied_output
    assert result.weight_names == ["blk.0.attn_q.weight"]
    assert result.inverse_weight_names == ["token_embd.weight"]

    reader1 = GGUFReader(shards[0])
    fields = {k: f.contents() for k, f in reader1.fields.items()}
    assert fields["prism.hadamard.version"] == 2
    assert fields["prism.hadamard.tied_output"] is True
    assert fields["prism.hadamard.weight_names"] == ["blk.0.attn_q.weight"]
    assert fields["prism.hadamard.inverse_weight_names"] == ["token_embd.weight"]

    for shard in shards[1:]:
        tensors_by_name = {t.name: t for t in GGUFReader(shard).tensors}
        if "token_embd.weight" in tensors_by_name:
            expected = fold_tensor(tensors["token_embd.weight"], GGMLQuantizationType.BF16, 256)
            np.testing.assert_array_equal(tensors_by_name["token_embd.weight"].data, expected)


def test_split_in_place_rejects_bad_inputs(tmp_path):
    tensors = make_split_tensors()
    shards = make_split_gguf(tmp_path, tensors)

    # in_place refuses an output path
    with pytest.raises(HadamardFoldError, match="output_path"):
        fold_gguf(shards[0], tmp_path / "out.gguf", ["blk\\.0\\."], block_size=256, in_place=True)

    # a single file (or a first shard with tensors) has no KV-only shard 1
    single = tmp_path / "single.gguf"
    writer = GGUFWriter(single, "flint")
    writer.add_tensor("blk.0.attn_q.weight", tensors["blk.0.attn_q.weight"], raw_dtype=GGMLQuantizationType.BF16)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    with pytest.raises(HadamardFoldError, match="KV-only first shard"):
        fold_gguf(single, None, ["blk\\.0\\."], block_size=256, in_place=True)

    # block size must divide every selected input dimension across all shards
    with pytest.raises(HadamardFoldError, match="does not divide input dimension 256"):
        fold_gguf(shards[0], None, ["blk\\.0\\."], block_size=512, in_place=True)


def test_split_in_place_cli(tmp_path):
    tensors = make_split_tensors()
    shards = make_split_gguf(tmp_path, tensors, stem="cli-model")
    pattern = r"blk\.0\.(attn_q|ffn_(gate|down)_exps)\.weight"

    result = subprocess.run(
        [sys.executable, str(FOLD_SCRIPT), str(shards[0]), "--in-place", "--block-size", "256", pattern],
        capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    assert "no tensor matched" not in result.stderr

    reader1 = GGUFReader(shards[0])
    fields = {k: f.contents() for k, f in reader1.fields.items()}
    assert fields["prism.hadamard.block_size"] == 256
    assert fields["prism.hadamard.weight_names"] == [
        "blk.0.attn_q.weight", "blk.0.ffn_down_exps.weight", "blk.0.ffn_gate_exps.weight"]
    folded = {}
    for shard in shards[1:]:
        for tensor in GGUFReader(shard).tensors:
            folded[tensor.name] = tensor.data
    for name in fields["prism.hadamard.weight_names"]:
        expected = fold_tensor(tensors[name], GGMLQuantizationType.BF16, 256)
        np.testing.assert_array_equal(folded[name], expected)

    # --in-place with an output filename is a usage error
    bad = subprocess.run(
        [sys.executable, str(FOLD_SCRIPT), str(shards[0]), str(tmp_path / "x.gguf"), "--in-place", pattern],
        capture_output=True, text=True,
    )
    assert bad.returncode != 0
    assert "--in-place" in bad.stderr


def test_split_out_matches_single_file_fold(tmp_path):
    tensors = make_split_tensors()
    shards = make_split_gguf(tmp_path, tensors, stem="in-model")

    # reference: the same tensors folded through the single-file path
    single = tmp_path / "single.gguf"
    writer = GGUFWriter(single, "flint")
    for name, data in tensors.items():
        writer.add_tensor(name, data, raw_dtype=GGMLQuantizationType.BF16)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    reference = fold_gguf(single, tmp_path / "single-folded.gguf",
                          ["blk\\.0\\.(attn_q|ffn_(gate|down)_exps)\\.weight"], block_size=256)

    result = fold_gguf(shards[0], tmp_path / "out.gguf",
                       ["blk\\.0\\.(attn_q|ffn_(gate|down)_exps)\\.weight"], block_size=256)
    assert result.weight_names == reference.weight_names
    assert result.inverse_weight_names == reference.inverse_weight_names
    assert result.version == reference.version and not result.tied_output
    assert result.block_size == reference.block_size and result.sign_mode == reference.sign_mode

    out_shards = [tmp_path / f"out-{i + 1:05d}-of-00003.gguf" for i in range(3)]
    assert all(s.exists() for s in out_shards)

    # tensor-to-shard assignment is preserved exactly, in the input's per-shard order
    for src, dst in zip(shards, out_shards):
        src_names = [t.name for t in GGUFReader(src).tensors]
        dst_names = [t.name for t in GGUFReader(dst).tensors]
        assert dst_names == src_names

    # folded tensor values match the single-file fold element-wise
    folded_out: dict[str, np.ndarray] = {}
    for shard in out_shards:
        for tensor in GGUFReader(shard).tensors:
            folded_out[tensor.name] = tensor.data
    folded_single = {t.name: t.data for t in GGUFReader(tmp_path / "single-folded.gguf").tensors}
    assert sorted(folded_out) == sorted(folded_single)
    for name in folded_out:
        np.testing.assert_array_equal(folded_out[name], folded_single[name])

    # shard 1: full prism.hadamard.* set on top of the copied KV, still KV-only
    reader1 = GGUFReader(out_shards[0])
    assert reader1.get_field("GGUF.tensor_count").contents() == 0
    fields = {k: f.contents() for k, f in reader1.fields.items()}
    assert fields["prism.hadamard.version"] == 1
    assert fields["prism.hadamard.tied_output"] is False
    assert fields["prism.hadamard.block_size"] == 256
    assert fields["prism.hadamard.transform"] == HADAMARD_TRANSFORM
    assert fields["prism.hadamard.axis"] == HADAMARD_AXIS
    assert fields["prism.hadamard.sign_mode"] == "identity"
    assert fields["prism.hadamard.weight_names"] == [
        "blk.0.attn_q.weight", "blk.0.ffn_down_exps.weight", "blk.0.ffn_gate_exps.weight"]
    assert fields["prism.hadamard.gdn_v_grouped"] is False
    assert "prism.hadamard.sign_widths" not in fields
    assert "prism.hadamard.inverse_weight_names" not in fields
    assert fields["split.no"] == 0 and fields["split.count"] == 3 and fields["split.tensors.count"] == 4
    assert fields["general.name"] == "hadamard-fold-split-test"

    # shards 2..N carry only the folded data, no prism.hadamard.* keys
    for shard in out_shards[1:]:
        shard_fields = {k for k in GGUFReader(shard).fields if k.startswith("prism.hadamard.")}
        assert not shard_fields


def test_split_out_refold_refused(tmp_path):
    tensors = make_split_tensors()
    shards = make_split_gguf(tmp_path, tensors, stem="first")
    out = tmp_path / "out.gguf"
    fold_gguf(shards[0], out, ["blk\\.0\\.(attn_q|ffn_(gate|down)_exps)\\.weight"], block_size=256)
    out_shards = sorted(tmp_path.glob("out-*-of-*.gguf"))
    hashes = [file_hash(s) for s in out_shards]

    # refolding the folded split is refused
    with pytest.raises(HadamardFoldError, match="already has"):
        fold_gguf(out_shards[0], tmp_path / "again.gguf", ["blk\\.0\\."], block_size=256)

    # existing output shards are never clobbered
    with pytest.raises(HadamardFoldError, match="already exist"):
        fold_gguf(shards[0], out, ["blk\\.0\\."], block_size=256)
    assert [file_hash(s) for s in out_shards] == hashes

    # an output stem equal to the input stem would overwrite the input
    with pytest.raises(HadamardFoldError, match="overwrite the input shard"):
        fold_gguf(shards[0], shards[0], ["blk\\.0\\."], block_size=256)
    assert [file_hash(s) for s in out_shards] == hashes


def test_split_out_single_file_input_unchanged(tmp_path):
    src = tmp_path / "src.gguf"
    make_test_gguf(src)
    out = tmp_path / "folded.gguf"
    fold_gguf(src, out, ["blk\\.0\\.(attn_q|ffn_down)\\.weight", "output.weight"], block_size=256)
    # exactly one output file, no shard-style siblings
    assert out.exists()
    assert not list(tmp_path.glob("folded-*-of-*.gguf"))
    assert [t.name for t in GGUFReader(out).tensors] == [
        "token_embd.weight", "blk.0.attn_q.weight", "blk.0.attn_q.bias",
        "blk.0.attn_q_norm.weight", "blk.0.ffn_down.weight", "output.weight"]


def test_split_out_output_path_as_shard_name(tmp_path):
    tensors = make_split_tensors()
    shards = make_split_gguf(tmp_path, tensors, stem="in-model")
    # a shard-like output path donates its stem, like the GGUFWriter split naming
    fold_gguf(shards[0], tmp_path / "res-00001-of-00003.gguf",
              ["blk\\.0\\.attn_q\\.weight"], block_size=256)
    for i in range(1, 4):
        assert (tmp_path / f"res-{i:05d}-of-00003.gguf").exists()


def test_split_out_cli(tmp_path):
    tensors = make_split_tensors()
    shards = make_split_gguf(tmp_path, tensors, stem="cli-model")
    pattern = r"blk\.0\.(attn_q|ffn_(gate|down)_exps)\.weight"

    result = subprocess.run(
        [sys.executable, str(FOLD_SCRIPT), str(shards[0]), str(tmp_path / "cli-out.gguf"),
         pattern, "--block-size", "256"],
        capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    assert "no tensor matched" not in result.stderr

    out_shards = [tmp_path / f"cli-out-{i + 1:05d}-of-00003.gguf" for i in range(3)]
    assert all(s.exists() for s in out_shards)
    reader1 = GGUFReader(out_shards[0])
    fields = {k: f.contents() for k, f in reader1.fields.items()}
    assert fields["prism.hadamard.block_size"] == 256
    assert fields["prism.hadamard.weight_names"] == [
        "blk.0.attn_q.weight", "blk.0.ffn_down_exps.weight", "blk.0.ffn_gate_exps.weight"]
    folded = {}
    for shard in out_shards[1:]:
        for tensor in GGUFReader(shard).tensors:
            folded[tensor.name] = tensor.data
    for name in fields["prism.hadamard.weight_names"]:
        expected = fold_tensor(tensors[name], GGMLQuantizationType.BF16, 256)
        np.testing.assert_array_equal(folded[name], expected)


# ---------------------------------------------------------------------------
# fold-on-quantize: llama-quantize --fold vs the two-step path
# (gguf_hadamard_fold -> llama-quantize on the fold copy)
# ---------------------------------------------------------------------------

REPO_ROOT = Path(__file__).parent.parent.parent
QUANTIZE_BIN = Path(os.environ.get("LLAMA_QUANTIZE_BIN", str(REPO_ROOT / "build" / "bin" / "llama-quantize")))

requires_llama_quantize = pytest.mark.skipif(
    not QUANTIZE_BIN.exists(), reason=f"llama-quantize binary not found at {QUANTIZE_BIN}")

TQ_PATTERN = r"blk\.0\.(attn_q|attn_k|attn_v|attn_output|ffn_gate|ffn_up|ffn_down)\.weight"


def make_quantize_fixture(path: Path) -> dict[str, np.ndarray]:
    """A small loadable llama model: BF16 matmul weights, F32 norms, a minimal vocab."""
    writer = GGUFWriter(path, "llama")
    writer.add_uint32("llama.context_length", 512)
    writer.add_uint32("llama.embedding_length", 512)
    writer.add_uint32("llama.feed_forward_length", 1024)
    writer.add_uint32("llama.block_count", 1)
    writer.add_uint32("llama.attention.head_count", 8)
    writer.add_uint32("llama.attention.head_count_kv", 8)
    writer.add_uint32("llama.rope.dimension_count", 64)
    writer.add_float32("llama.attention.layer_norm_rms_epsilon", 1e-5)
    writer.add_string("general.name", "fold-on-quantize-test")
    writer.add_tokenizer_model("llama")
    toks = ["<unk>", "<s>", "</s>"] + ["t%d" % i for i in range(61)]
    writer.add_token_list(toks)
    writer.add_token_scores([0.0] * len(toks))
    writer.add_token_types([2, 3, 3] + [1] * (len(toks) - 3))

    rng = np.random.default_rng(23)
    norm_f32 = lambda n: np.ones(n, dtype=np.float32) * 1.02
    tensors = {
        "token_embd.weight": (rng.standard_normal((64, 512)) * 0.05).astype(np.float32),
        "blk.0.attn_norm.weight": norm_f32(512),
        "blk.0.attn_q.weight": (rng.standard_normal((512, 512)) * 0.05),
        "blk.0.attn_k.weight": (rng.standard_normal((512, 512)) * 0.05),
        "blk.0.attn_v.weight": (rng.standard_normal((512, 512)) * 0.05),
        "blk.0.attn_output.weight": (rng.standard_normal((512, 512)) * 0.05),
        "blk.0.ffn_norm.weight": norm_f32(512),
        "blk.0.ffn_gate.weight": (rng.standard_normal((1024, 512)) * 0.05),
        "blk.0.ffn_up.weight": (rng.standard_normal((1024, 512)) * 0.05),
        "blk.0.ffn_down.weight": (rng.standard_normal((512, 1024)) * 0.05),
        "output_norm.weight": norm_f32(512),
        "output.weight": (rng.standard_normal((64, 512)) * 0.05),
    }
    for name, data in tensors.items():
        if name.endswith("norm.weight"):
            writer.add_tensor(name, data)
            continue
        f32 = data.astype(np.float32)
        u32 = f32.view(np.uint32)
        rounded = u32 + np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
        bits = (rounded & np.uint32(0xFFFF0000)) >> np.uint32(16)
        writer.add_tensor(name, bits.astype(np.uint16).view(np.uint8).reshape(f32.shape[:-1] + (f32.shape[-1] * 2,)),
                          raw_dtype=GGMLQuantizationType.BF16)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return tensors


def run_llama_quantize(args: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run([str(QUANTIZE_BIN)] + args, capture_output=True, text=True)


def two_step_baseline(tmp_path: Path, src: Path, out: Path, pattern: str,
                      block_size: int = DEFAULT_BLOCK_SIZE) -> None:
    """gguf_hadamard_fold -> llama-quantize on the fold copy."""
    folded = tmp_path / "folded-copy.gguf"
    result = subprocess.run(
        [sys.executable, str(FOLD_SCRIPT), str(src), str(folded), pattern,
         "--block-size", str(block_size), "--sign-mode", "identity"],
        capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    quantized = run_llama_quantize([str(folded), str(out), "PTQ1_0"])
    assert quantized.returncode == 0, quantized.stderr


@requires_llama_quantize
def test_fold_on_quantize_matches_two_step(tmp_path):
    src = tmp_path / "src.gguf"
    make_quantize_fixture(src)
    src_hash = file_hash(src)
    src_stat = src.stat()

    out_base = tmp_path / "out-base.gguf"
    two_step_baseline(tmp_path, src, out_base, TQ_PATTERN)

    out_one = tmp_path / "out-one.gguf"
    result = run_llama_quantize(["--fold=" + TQ_PATTERN, str(src), str(out_one), "PTQ1_0"])
    assert result.returncode == 0, result.stderr

    # the one-shot path must produce the same file as the two-step path
    assert file_hash(out_base) == file_hash(out_one)

    # the prism.hadamard.* set describes exactly the folded tensors
    fields = {k: f.contents() for k, f in GGUFReader(out_one).fields.items() if k.startswith("prism.hadamard.")}
    assert fields["prism.hadamard.version"] == 1
    assert fields["prism.hadamard.tied_output"] is False
    assert fields["prism.hadamard.block_size"] == DEFAULT_BLOCK_SIZE
    assert fields["prism.hadamard.sign_mode"] == "identity"
    assert fields["prism.hadamard.weight_names"] == sorted([
        "blk.0.attn_q.weight", "blk.0.attn_k.weight", "blk.0.attn_v.weight",
        "blk.0.attn_output.weight", "blk.0.ffn_gate.weight", "blk.0.ffn_up.weight",
        "blk.0.ffn_down.weight"])
    assert "prism.hadamard.sign_widths" not in fields
    assert "prism.hadamard.inverse_weight_names" not in fields

    # the source is never modified
    assert file_hash(src) == src_hash
    assert src.stat().st_mtime_ns == src_stat.st_mtime_ns
    assert src.stat().st_size == src_stat.st_size


@requires_llama_quantize
def test_fold_on_quantize_split_matches_two_step(tmp_path):
    # 2-shard split source, quantized with --keep-split on both paths
    src = tmp_path / "src.gguf"
    make_quantize_fixture(src)
    split_result = subprocess.run(
        [str(QUANTIZE_BIN.parent / "llama-gguf-split"), "--split-max-tensors", "6",
         str(src), str(tmp_path / "split.gguf")],
        capture_output=True, text=True,
    )
    assert split_result.returncode == 0, split_result.stderr
    shards = [tmp_path / f"split.gguf-{i + 1:05d}-of-00002.gguf" for i in range(2)]
    assert all(s.exists() for s in shards)
    src_stats = [(s.stat().st_mtime_ns, s.stat().st_size) for s in shards]

    out_base = tmp_path / "out-base.gguf"
    folded = tmp_path / "folded.gguf"
    fold_result = subprocess.run(
        [sys.executable, str(FOLD_SCRIPT), str(shards[0]), str(folded), TQ_PATTERN,
         "--block-size", str(DEFAULT_BLOCK_SIZE), "--sign-mode", "identity"],
        capture_output=True, text=True,
    )
    assert fold_result.returncode == 0, fold_result.stderr
    quantized = run_llama_quantize(["--keep-split", str(tmp_path / "folded-00001-of-00002.gguf"), str(out_base), "PTQ1_0"])
    assert quantized.returncode == 0, quantized.stderr

    out_one = tmp_path / "out-one.gguf"
    result = run_llama_quantize(
        ["--fold=" + TQ_PATTERN, "--keep-split", str(shards[0]), str(out_one), "PTQ1_0"])
    assert result.returncode == 0, result.stderr

    for i in range(2):
        base = tmp_path / f"out-base-{i + 1:05d}-of-00002.gguf"
        one = tmp_path / f"out-one-{i + 1:05d}-of-00002.gguf"
        assert base.exists() and one.exists()
        assert file_hash(base) == file_hash(one), f"shard {i + 1} differs"

    # the source shards are never modified
    assert [(s.stat().st_mtime_ns, s.stat().st_size) for s in shards] == src_stats


@requires_llama_quantize
def test_fold_on_quantize_refuses_folded_input(tmp_path):
    src = tmp_path / "src.gguf"
    make_quantize_fixture(src)
    out = tmp_path / "out.gguf"
    assert run_llama_quantize(["--fold=" + TQ_PATTERN, str(src), str(out), "PTQ1_0"]).returncode == 0

    # folding a folded model would corrupt it: refused before any work starts
    again = run_llama_quantize(["--fold=" + TQ_PATTERN, str(out), str(tmp_path / "twice.gguf"), "PTQ1_0"])
    assert again.returncode != 0
    assert "folding a folded model would corrupt it" in again.stderr
    assert not (tmp_path / "twice.gguf").exists()


@requires_llama_quantize
def test_fold_on_quantize_rejects_bad_block_size(tmp_path):
    src = tmp_path / "src.gguf"
    make_quantize_fixture(src)
    out = tmp_path / "out.gguf"
    # block size must divide every folded input dimension (256 does not divide 1024? it does;
    # use a non-power-of-two size, refused by the CLI parser)
    result = run_llama_quantize(["--fold=" + TQ_PATTERN, "--fold-block-size", "300",
                                 str(src), str(out), "PTQ1_0"])
    assert result.returncode != 0
    assert "power of two" in result.stderr
