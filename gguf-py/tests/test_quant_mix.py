#!/usr/bin/env python3

# Test gguf_quant_mix: the manifest built from the per-tensor stats, the recipe
# resolution (first match wins, every quantizable tensor covered), the size
# accounting, the rules file handed to the loader, and the prepare command
# against a fake llama-quantize.

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

# Necessary to load the local gguf package
if "NO_LOCAL_GGUF" not in os.environ and (Path(__file__).parent.parent.parent / 'gguf-py').exists():
    sys.path.insert(0, str(Path(__file__).parent.parent))

import gguf

_SCRIPT = Path(__file__).parent.parent / 'gguf' / 'scripts' / 'gguf_quant_mix.py'
_spec = importlib.util.spec_from_file_location('gguf_quant_mix', _SCRIPT)
assert _spec is not None and _spec.loader is not None
gguf_quant_mix = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gguf_quant_mix)

N_ELEMENTS = 256

TENSORS = [
    # name, ne, quantizable
    ('token_embd.weight',    [256, 64], True),
    ('blk.0.attn_q.weight',  [256, 256], True),
    ('blk.1.attn_q.weight',  [256, 256], True),
    ('blk.0.attn_norm.weight', [256], False),
]

# the MTP head of a model with block_count 3 and nextn_predict_layers 1
MTP_TENSOR = ('blk.2.attn_q.weight', [256, 256], True)
MTP_NAME = MTP_TENSOR[0]

# bytes per tensor and type, as llama-quantize would report them
ROW_BYTES = {'q4_k': 144, 'q8_0': 272}


def tensors_of(mtp: bool) -> list[tuple[str, list[int], bool]]:
    return TENSORS + ([MTP_TENSOR] if mtp else [])


def write_base(path: Path, qtype: gguf.GGMLQuantizationType = gguf.GGMLQuantizationType.F32,
               mtp: bool = False, blocks: int = 0, nextn: int = 0) -> None:
    writer = gguf.GGUFWriter(path, arch='llama')
    if blocks:
        writer.add_block_count(blocks)
    if nextn:
        writer.add_nextn_predict_layers(nextn)
    for name, ne, _ in tensors_of(mtp):
        if qtype == gguf.GGMLQuantizationType.F32:
            writer.add_tensor(name, np.zeros(ne, dtype=np.float32), raw_shape=ne, raw_dtype=qtype)
        else:
            n_elements = int(np.prod(ne))
            raw = np.zeros(n_elements * gguf.constants.GGML_QUANT_SIZES[qtype][1] // gguf.constants.GGML_QUANT_SIZES[qtype][0], dtype=np.uint8)
            writer.add_tensor(name, raw, raw_shape=gguf.quants.quant_shape_to_byte_shape(tuple(ne), qtype), raw_dtype=qtype)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def stats_row(name: str, ne: list[int], type_name: str, nbytes: int, quantizable: bool, quantized: bool | None = None) -> dict:
    n_elements = 1
    for dim in ne:
        n_elements *= dim
    return {
        'name': name,
        'type': type_name,
        'ne': ne + [1] * (4 - len(ne)),
        'n_elements': n_elements,
        'bytes': nbytes,
        'quantizable': quantizable,
        'quantized': quantizable if quantized is None else quantized,
        'nmse': 0.01 if quantizable else 0,
        'cos': 0.99 if quantizable else 1,
        'max_err': 0.1 if quantizable else 0,
    }


def write_stats(store: Path, type_name: str, mtp: bool = False, mtp_quantized: bool = False) -> None:
    (store / 'stats').mkdir(parents=True, exist_ok=True)
    with open(store / 'stats' / f'{type_name}.jsonl', 'w', encoding='utf-8') as f:
        for name, ne, quantizable in tensors_of(mtp):
            if name == MTP_NAME:
                # the MTP head keeps the type of the model unless the variant is stale
                nbytes = 256 * ROW_BYTES[type_name] if mtp_quantized else 256 * 256 * 4
                f.write(json.dumps(stats_row(name, ne, type_name if mtp_quantized else 'f32', nbytes, True, mtp_quantized)) + '\n')
                continue
            # one row of 256 values is one block of the quantized type
            nbytes = ne[1] * ROW_BYTES[type_name] if quantizable else N_ELEMENTS * 4
            f.write(json.dumps(stats_row(name, ne, type_name if quantizable else 'f32', nbytes, quantizable)) + '\n')


class TestQuantMix(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)
        self.base = self.dir / 'base.gguf'
        self.store = self.dir / 'store'
        write_base(self.base)
        for type_name in ROW_BYTES:
            write_stats(self.store, type_name)
        self.manifest = gguf_quant_mix.build_manifest(self.base, list(ROW_BYTES), self.store, None)
        with open(self.store / 'manifest.json', 'w', encoding='utf-8') as f:
            json.dump(self.manifest, f)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_parse_type_list(self) -> None:
        self.assertEqual(gguf_quant_mix.parse_type_list('Q4_K, q8_0'), ['q4_k', 'q8_0'])
        for bad in ('', 'q4_k,q4_k', 'pq2_0', 'q4_k,ptq1_0', 'q4_k,pq2_0m'):
            with self.assertRaises(ValueError, msg=bad):
                gguf_quant_mix.parse_type_list(bad)

    def test_manifest(self) -> None:
        self.assertEqual(self.manifest['architecture'], 'llama')
        self.assertEqual(self.manifest['types'], ['q4_k', 'q8_0'])
        self.assertEqual(self.manifest['mtp_layers'], [])
        self.assertEqual(len(self.manifest['tensors']), len(TENSORS))

        q = self.manifest['tensors']['blk.1.attn_q.weight']
        self.assertEqual((q['layer'], q['kind']), (1, 'attn_q.weight'))
        self.assertEqual(q['ne'], [256, 256])
        self.assertEqual(q['n_elements'], 256 * 256)
        self.assertTrue(q['quantizable'])
        self.assertEqual(q['variants']['q4_k']['bytes'], 256 * 144)
        self.assertEqual(q['variants']['q8_0']['type'], 'q8_0')
        self.assertAlmostEqual(q['variants']['q4_k']['nmse'], 0.01)

        norm = self.manifest['tensors']['blk.0.attn_norm.weight']
        self.assertEqual((norm['layer'], norm['kind']), (0, 'attn_norm.weight'))
        self.assertFalse(norm['quantizable'])

        embd = self.manifest['tensors']['token_embd.weight']
        self.assertIsNone(embd['layer'])

    def test_manifest_size(self) -> None:
        sizes = gguf_quant_mix.manifest_size(self.manifest)
        self.assertEqual(sizes['q4_k'], 2 * 256 * 144 + 64 * 144 + N_ELEMENTS * 4)
        self.assertEqual(sizes['q8_0'], 2 * 256 * 272 + 64 * 272 + N_ELEMENTS * 4)

    def test_manifest_rejects_bad_stats(self) -> None:
        with open(self.store / 'stats' / 'q4_k.jsonl', 'a', encoding='utf-8') as f:
            f.write('{"name": "blk.0.attn_q.weight", "type": "q4_K"}\n')
        with self.assertRaises(ValueError):
            gguf_quant_mix.build_manifest(self.base, ['q4_k'], self.store, None)

        write_stats(self.store, 'q4_k')
        with open(self.store / 'stats' / 'q4_k.jsonl', 'a', encoding='utf-8') as f:
            f.write('{not json\n')
        with self.assertRaises(ValueError):
            gguf_quant_mix.build_manifest(self.base, ['q4_k'], self.store, None)

        write_stats(self.store, 'q4_k')
        with open(self.store / 'stats' / 'q4_k.jsonl', 'w', encoding='utf-8') as f:
            f.write(json.dumps(stats_row('blk.0.attn_q.weight', [256, 256], 'q4_K', 1, True)) + '\n')
        with self.assertRaises(ValueError):
            gguf_quant_mix.build_manifest(self.base, ['q4_k'], self.store, None)

    def test_mtp_layers(self) -> None:
        reader = gguf.GGUFReader(self.base, 'r')
        self.assertEqual(gguf_quant_mix.mtp_layers(reader), set())
        self.assertEqual(gguf_quant_mix.mtp_tensors(reader), {})

        path = self.dir / 'mtp.gguf'
        write_base(path, mtp=True, blocks=3, nextn=1)
        reader = gguf.GGUFReader(path, 'r')
        self.assertEqual(gguf_quant_mix.mtp_layers(reader), {2})
        self.assertEqual(gguf_quant_mix.mtp_tensors(reader), {MTP_NAME: 'F32'})

        # the head is the last nextn_predict_layers blocks, and only when the model has a trunk
        for blocks, nextn, expected in ((3, 0, set()), (3, 3, set()), (4, 2, {2, 3})):
            write_base(path, mtp=True, blocks=blocks, nextn=nextn)
            self.assertEqual(gguf_quant_mix.mtp_layers(gguf.GGUFReader(path, 'r')), expected, msg=f'{blocks} blocks, {nextn} nextn')

    def test_mtp_head_is_not_quantizable(self) -> None:
        base = self.dir / 'mtp.gguf'
        store = self.dir / 'mtp-store'
        write_base(base, mtp=True, blocks=3, nextn=1)
        for type_name in ROW_BYTES:
            write_stats(store, type_name, mtp=True)

        manifest = gguf_quant_mix.build_manifest(base, list(ROW_BYTES), store, None)
        self.assertEqual(manifest['mtp_layers'], [2])

        mtp = manifest['tensors'][MTP_NAME]
        self.assertFalse(mtp['quantizable'])
        self.assertEqual(mtp['base_type'], 'F32')
        self.assertEqual(mtp['base_bytes'], 256 * 256 * 4)
        self.assertFalse(mtp['variants']['q4_k']['quantized'])
        self.assertTrue(manifest['tensors']['blk.1.attn_q.weight']['quantizable'])

        # a recipe neither needs nor gets a rule for the head, and its size is the size in the model
        selection = gguf_quant_mix.resolve_recipe(manifest, {'id': 'r1', 'rules': [['.*', 'q4_k']]})
        self.assertNotIn(MTP_NAME, selection)
        self.assertEqual(gguf_quant_mix.recipe_size(manifest, selection),
                         64 * 144 + 2 * 256 * 144 + N_ELEMENTS * 4 + 256 * 256 * 4)

        rules_path = self.dir / 'mtp-rules.txt'
        gguf_quant_mix.render_rules(manifest, selection, store, rules_path)
        self.assertNotIn(MTP_NAME, rules_path.read_text(encoding='utf-8'))

        # a variant whose head was quantized is refused
        write_stats(store, 'q4_k', mtp=True, mtp_quantized=True)
        with self.assertRaises(ValueError):
            gguf_quant_mix.build_manifest(base, ['q4_k'], store, None)

    def test_is_quantized_type(self) -> None:
        for name, expected in (('F16', False), ('BF16', False), ('F32', False), ('Q8_0', True), ('IQ3_XXS', True), ('TQ3_1S', True)):
            self.assertEqual(gguf_quant_mix.is_quantized_type(name), expected, msg=name)

    def test_variant_state(self) -> None:
        names = {name for name, _, _ in TENSORS}
        stats = self.store / 'stats' / 'q4_k.jsonl'

        self.assertEqual(gguf_quant_mix.variant_state(stats, names, {}), '')
        self.assertEqual(gguf_quant_mix.variant_state(self.store / 'stats' / 'nope.jsonl', names, {}), 'the stats are incomplete')

        # a run that stopped in the middle of the model, and one that stopped in the middle of a line
        lines = stats.read_text(encoding='utf-8').splitlines()
        stats.write_text('\n'.join(lines[:-1]) + '\n', encoding='utf-8')
        self.assertEqual(gguf_quant_mix.variant_state(stats, names, {}), 'the stats are incomplete')
        stats.write_text('\n'.join(lines[:-1]) + '\n' + lines[-1][:20], encoding='utf-8')
        self.assertEqual(gguf_quant_mix.variant_state(stats, names, {}), 'the stats are incomplete')

        write_stats(self.store, 'q4_k')
        self.assertEqual(gguf_quant_mix.variant_state(stats, names, {'blk.1.attn_q.weight'}), 'the MTP head is quantized')
        self.assertEqual(gguf_quant_mix.variant_state(stats, names, {'blk.9.attn_q.weight'}), '')

    def test_resolve_recipe_first_match_wins(self) -> None:
        recipe = {'id': 'r1', 'rules': [
            ['blk\\.0\\.attn_q\\.weight', 'q8_0'],
            ['blk\\.[0-9]+\\..*', 'q4_k'],
            ['.*', 'q4_k'],
        ]}
        selection = gguf_quant_mix.resolve_recipe(self.manifest, recipe)
        self.assertEqual(selection, {
            'token_embd.weight': 'q4_k',
            'blk.0.attn_q.weight': 'q8_0',
            'blk.1.attn_q.weight': 'q4_k',
        })
        # the norm tensor is not quantizable, it keeps the type of the model
        self.assertNotIn('blk.0.attn_norm.weight', selection)

    def test_resolve_recipe_full_match(self) -> None:
        # 'blk.0' alone must not match 'blk.0.attn_q.weight'
        recipe = {'id': 'r1', 'rules': [['blk\\.0', 'q8_0'], ['.*', 'q4_k']]}
        selection = gguf_quant_mix.resolve_recipe(self.manifest, recipe)
        self.assertEqual(selection['blk.0.attn_q.weight'], 'q4_k')

    def test_resolve_recipe_errors(self) -> None:
        with self.assertRaises(ValueError):
            gguf_quant_mix.resolve_recipe(self.manifest, {'id': 'r1', 'rules': [['blk\\.0\\..*', 'q4_k']]})
        with self.assertRaises(ValueError):
            gguf_quant_mix.resolve_recipe(self.manifest, {'id': 'r1', 'rules': [['.*', 'q6_k']]})
        with self.assertRaises(ValueError):
            gguf_quant_mix.resolve_recipe(self.manifest, {'id': 'r1', 'rules': [['[', 'q4_k']]})

    def test_recipe_size(self) -> None:
        selection = gguf_quant_mix.resolve_recipe(self.manifest, {'id': 'r1', 'rules': [
            ['blk\\.0\\.attn_q\\.weight', 'q8_0'],
            ['.*', 'q4_k'],
        ]})
        expected = 64 * 144 + 256 * 272 + 256 * 144 + N_ELEMENTS * 4
        self.assertEqual(gguf_quant_mix.recipe_size(self.manifest, selection), expected)

        n_elements = 64 * 256 + 2 * 256 * 256 + N_ELEMENTS
        self.assertAlmostEqual(gguf_quant_mix.recipe_bpw(self.manifest, selection), 8.0 * expected / n_elements)

    def test_render_rules(self) -> None:
        selection = gguf_quant_mix.resolve_recipe(self.manifest, {'id': 'r1', 'rules': [
            ['blk\\.0\\.attn_q\\.weight', 'q8_0'],
            ['.*', 'q4_k'],
        ]})
        rules_path = self.dir / 'rules' / 'r1.txt'
        rules_path.parent.mkdir()
        gguf_quant_mix.render_rules(self.manifest, selection, self.store, rules_path)

        lines = [line for line in rules_path.read_text(encoding='utf-8').splitlines() if line and not line.startswith('#')]
        store = self.store.resolve()
        self.assertEqual(lines, [
            f'token_embd.weight {(store / "variants" / "q4_k.gguf").as_posix()}',
            f'blk.0.attn_q.weight {(store / "variants" / "q8_0.gguf").as_posix()}',
            f'blk.1.attn_q.weight {(store / "variants" / "q4_k.gguf").as_posix()}',
        ])
        self.assertTrue(all(Path(line.split(' ')[1]).is_absolute() for line in lines))

    def test_load_recipes(self) -> None:
        path = self.dir / 'recipes.json'
        recipes = [{'id': 'a', 'rules': [['.*', 'q4_k']]}, {'id': 'b', 'rules': [['.*', 'q8_0']]}]

        path.write_text(json.dumps(recipes), encoding='utf-8')
        self.assertEqual(gguf_quant_mix.load_recipes(path), recipes)

        path.write_text(json.dumps({'recipes': recipes}), encoding='utf-8')
        self.assertEqual(gguf_quant_mix.load_recipes(path), recipes)

        for bad in ([], {'recipes': []}, [{'rules': [['.*', 'q4_k']]}], [{'id': 'a'}],
                    [{'id': 'a', 'rules': [['.*', 'q4_k']]}, {'id': 'a', 'rules': [['.*', 'q8_0']]}]):
            path.write_text(json.dumps(bad), encoding='utf-8')
            with self.assertRaises(ValueError, msg=str(bad)):
                gguf_quant_mix.load_recipes(path)

    def test_parse_results(self) -> None:
        output = """
====== KL divergence statistics ======
Mean    KLD:   0.012345 \u00b1   0.000123
Maximum KLD:   0.500000
Median  KLD:   0.010000

====== Perplexity statistics ======
Mean PPL(Q)                   :  10.555300 \u00b1   0.100000
Mean PPL(base)                :  10.100000 \u00b1   0.100000

====== Token probability statistics ======
Same top p: 95.500 \u00b1 0.500 %
"""
        results = gguf_quant_mix.parse_results(output)
        self.assertAlmostEqual(results['kld'], 0.012345)
        self.assertAlmostEqual(results['kld_unc'], 0.000123)
        self.assertAlmostEqual(results['ppl'], 10.5553)
        self.assertAlmostEqual(results['ppl_unc'], 0.1)
        self.assertAlmostEqual(results['same_top'], 95.5)

        empty = gguf_quant_mix.parse_results('nothing here')
        self.assertNotEqual(empty['kld'], empty['kld'])

    def test_cmd_size(self) -> None:
        path = self.dir / 'recipes.json'
        path.write_text(json.dumps([{'id': 'r1', 'rules': [['.*', 'q4_k']]}]), encoding='utf-8')

        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            gguf_quant_mix.cmd_size(gguf_quant_mix.argparse.Namespace(store=self.store, recipes=path))
        self.assertIn('r1:', out.getvalue())
        self.assertIn('q4_k', out.getvalue())

    def write_fake_quantize(self) -> Path:
        """A stand-in for llama-quantize that records its calls and honours the MTP pin file."""
        fake = self.dir / 'fake-quantize'
        fake.write_text(f"""#!{sys.executable}
import json, os, shutil, sys
args = sys.argv[1:]
stats = args[args.index('--tensor-stats') + 1]
assert args[0] == '--pure'
names = {[t[0] for t in TENSORS]!r}
if '--tensor-type-file' in args:
    pins = open(args[args.index('--tensor-type-file') + 1]).read().split()
    assert pins == [r'^blk\\.2\\.attn_q\\.weight$=f32'], pins
    names = names + [{MTP_NAME!r}]
inp, out, ftype = args[-3], args[-2], args[-1]
store = os.path.dirname(os.path.dirname(out))
with open(os.path.join(store, 'calls.log'), 'a') as f:
    f.write(ftype + '\\n')
if os.path.exists(os.path.join(store, 'fail')):
    open(out, 'wb').write(b'partial')
    open(stats, 'w').write('{{"name": "token_embd')
    sys.exit(1)
shutil.copyfile(inp, out)
with open(stats, 'w') as f:
    for name in names:
        quantizable = name not in ('blk.0.attn_norm.weight', {MTP_NAME!r})
        f.write(json.dumps({{'name': name, 'type': ftype.lower() if quantizable else 'f32', 'ne': [256, 256, 1, 1], 'n_elements': 65536,
                             'bytes': 1024, 'quantizable': quantizable, 'quantized': quantizable,
                             'nmse': 0.01, 'cos': 0.99, 'max_err': 0.1}}) + '\\n')
""", encoding='utf-8')
        fake.chmod(fake.stat().st_mode | stat.S_IXUSR)
        return fake

    def prepare_args(self, base: Path, store: Path, quantize: Path, **kwargs) -> object:
        values = dict(base=base, store=store, types='q4_k,q8_0', imatrix=None, quantize=quantize, threads=0, force=False)
        values.update(kwargs)
        return gguf_quant_mix.argparse.Namespace(**values)

    def calls(self, store: Path) -> list[str]:
        path = store / 'calls.log'
        return path.read_text(encoding='utf-8').split() if path.exists() else []

    @unittest.skipUnless(os.name == 'posix', 'the fake llama-quantize is a script with a shebang')
    def test_cmd_prepare(self) -> None:
        fake = self.write_fake_quantize()
        store = self.dir / 'new-store'
        args = self.prepare_args(self.base, store, fake)

        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(gguf_quant_mix.cmd_prepare(args), 0)

        self.assertTrue((store / 'variants' / 'q4_k.gguf').exists())
        self.assertTrue((store / 'variants' / 'q8_0.gguf').exists())
        self.assertEqual(self.calls(store), ['Q4_K', 'Q8_0'])
        self.assertEqual(list((store / 'variants').glob('.*tmp')), [])
        manifest = gguf_quant_mix.load_manifest(store)
        self.assertEqual(manifest['types'], ['q4_k', 'q8_0'])
        self.assertEqual(len(manifest['tensors']), len(TENSORS))
        self.assertIn('4 tensors, 3 quantizable', out.getvalue())

        # nothing changed: nothing runs
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(gguf_quant_mix.cmd_prepare(args), 0)
        self.assertEqual(self.calls(store), ['Q4_K', 'Q8_0'])

        # a quantized base model is refused
        quantized = self.dir / 'quantized.gguf'
        write_base(quantized, gguf.GGMLQuantizationType.Q8_0)
        with self.assertRaises(ValueError):
            gguf_quant_mix.cmd_prepare(self.prepare_args(quantized, store, fake))

    @unittest.skipUnless(os.name == 'posix', 'the fake llama-quantize is a script with a shebang')
    def test_cmd_prepare_mtp_and_stale_variants(self) -> None:
        fake = self.write_fake_quantize()
        base = self.dir / 'mtp.gguf'
        write_base(base, mtp=True, blocks=3, nextn=1)
        store = self.dir / 'mtp-store'
        args = self.prepare_args(base, store, fake)

        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(gguf_quant_mix.cmd_prepare(args), 0)

        self.assertEqual(self.calls(store), ['Q4_K', 'Q8_0'])
        self.assertIn('MTP head (layer(s) 2) is not quantized', out.getvalue())
        manifest = gguf_quant_mix.load_manifest(store)
        self.assertEqual(manifest['mtp_layers'], [2])
        self.assertFalse(manifest['tensors'][MTP_NAME]['quantizable'])

        # nothing changed: nothing runs
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(gguf_quant_mix.cmd_prepare(args), 0)
        self.assertEqual(self.calls(store), ['Q4_K', 'Q8_0'])

        # a run that stopped in the middle of the model left stats with a tensor missing
        stats = store / 'stats' / 'q4_k.jsonl'
        lines = stats.read_text(encoding='utf-8').splitlines()
        stats.write_text('\n'.join(lines[:-1]) + '\n', encoding='utf-8')
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(gguf_quant_mix.cmd_prepare(args), 0)
        self.assertEqual(self.calls(store), ['Q4_K', 'Q8_0', 'Q4_K'])

        # a variant made before the head was excluded has it quantized
        rows = [json.loads(line) for line in stats.read_text(encoding='utf-8').splitlines()]
        for row in rows:
            if row['name'] == MTP_NAME:
                row['quantized'] = True
                row['type'] = 'q4_k'
        stats.write_text(''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8')
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(gguf_quant_mix.cmd_prepare(args), 0)
        self.assertEqual(self.calls(store), ['Q4_K', 'Q8_0', 'Q4_K', 'Q4_K'])

        # a failed run leaves no file that looks finished and keeps the variant it could not replace
        (store / 'fail').touch()
        variant = store / 'variants' / 'q4_k.gguf'
        before = variant.read_bytes()
        with self.assertRaises(subprocess.CalledProcessError):
            gguf_quant_mix.cmd_prepare(self.prepare_args(base, store, fake, force=True))
        self.assertEqual(variant.read_bytes(), before)
        self.assertEqual(list((store / 'variants').glob('.*tmp')), [])
        self.assertEqual(list((store / 'stats').glob('.*tmp')), [])


if __name__ == '__main__':
    unittest.main()
