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

# bytes per tensor and type, as llama-quantize would report them
SIZES = {
    'q4_k': {'token_embd.weight': 64 * 144, 'blk.0.attn_q.weight': 256 * 144, 'blk.1.attn_q.weight': 256 * 144},
    'q8_0': {'token_embd.weight': 64 * 272, 'blk.0.attn_q.weight': 256 * 272, 'blk.1.attn_q.weight': 256 * 272},
}


def write_base(path: Path, qtype: gguf.GGMLQuantizationType = gguf.GGMLQuantizationType.F32) -> None:
    writer = gguf.GGUFWriter(path, arch='llama')
    for name, ne, _ in TENSORS:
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


def stats_row(name: str, ne: list[int], type_name: str, nbytes: int, quantizable: bool) -> dict:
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
        'quantized': quantizable,
        'nmse': 0.01 if quantizable else 0,
        'cos': 0.99 if quantizable else 1,
        'max_err': 0.1 if quantizable else 0,
    }


def write_stats(store: Path, type_name: str) -> None:
    (store / 'stats').mkdir(parents=True, exist_ok=True)
    with open(store / 'stats' / f'{type_name}.jsonl', 'w', encoding='utf-8') as f:
        for name, ne, quantizable in TENSORS:
            nbytes = SIZES[type_name].get(name, N_ELEMENTS * 4)
            f.write(json.dumps(stats_row(name, ne, type_name if quantizable else 'f32', nbytes, quantizable)) + '\n')


class TestQuantMix(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)
        self.base = self.dir / 'base.gguf'
        self.store = self.dir / 'store'
        write_base(self.base)
        for type_name in SIZES:
            write_stats(self.store, type_name)
        self.manifest = gguf_quant_mix.build_manifest(self.base, list(SIZES), self.store, None)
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

    @unittest.skipUnless(os.name == 'posix', 'the fake llama-quantize is a script with a shebang')
    def test_cmd_prepare(self) -> None:
        fake = self.dir / 'fake-quantize'
        fake.write_text(f"""#!{sys.executable}
import json, shutil, sys
args = sys.argv[1:]
stats = args[args.index('--tensor-stats') + 1]
assert args[0] == '--pure'
inp, out, ftype = args[-3], args[-2], args[-1]
shutil.copyfile(inp, out)
with open(inp, 'rb') as f:
    pass
names = ['token_embd.weight', 'blk.0.attn_q.weight', 'blk.1.attn_q.weight', 'blk.0.attn_norm.weight']
with open(stats, 'w') as f:
    for name in names:
        f.write(json.dumps({{'name': name, 'type': ftype.lower(), 'ne': [256, 256, 1, 1], 'n_elements': 65536,
                             'bytes': 1024, 'quantizable': name != 'blk.0.attn_norm.weight', 'quantized': True,
                             'nmse': 0.01, 'cos': 0.99, 'max_err': 0.1}}) + '\\n')
""", encoding='utf-8')
        fake.chmod(fake.stat().st_mode | stat.S_IXUSR)

        store = self.dir / 'new-store'
        args = gguf_quant_mix.argparse.Namespace(
            base=self.base, store=store, types='q4_k,q8_0', imatrix=None, quantize=fake, threads=0, force=False)

        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(gguf_quant_mix.cmd_prepare(args), 0)

        self.assertTrue((store / 'variants' / 'q4_k.gguf').exists())
        self.assertTrue((store / 'variants' / 'q8_0.gguf').exists())
        manifest = gguf_quant_mix.load_manifest(store)
        self.assertEqual(manifest['types'], ['q4_k', 'q8_0'])
        self.assertEqual(len(manifest['tensors']), len(TENSORS))
        self.assertIn('4 tensors, 3 quantizable', out.getvalue())

        # a quantized base model is refused
        quantized = self.dir / 'quantized.gguf'
        write_base(quantized, gguf.GGMLQuantizationType.Q8_0)
        args.base = quantized
        with self.assertRaises(ValueError):
            gguf_quant_mix.cmd_prepare(args)


if __name__ == '__main__':
    unittest.main()
