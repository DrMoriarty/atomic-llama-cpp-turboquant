#!/usr/bin/env python3
"""Search the best per-tensor quantization mix for a model.

`prepare` quantizes the whole model once per type with `llama-quantize --pure`
and writes a manifest with the size and the quantization error of every tensor.
`run` evaluates recipes: for each one it writes a rules file and lets
`llama-perplexity` load the tensors straight from the variant files, then
appends size and KLD to a JSONL file. `size` only computes the size.

A recipe is a list of `[pattern, type]` rules; the first rule whose pattern
matches the full tensor name (`re.fullmatch`) wins, so put the exceptions
first and end with a catch-all. Every quantizable tensor must be matched.

    {"id": "r1", "rules": [["blk\\.[0-9]+\\.ffn_down\\.weight", "q6_k"], ["blk\\.[0-3]\\..*", "q8_0"], [".*", "q4_k"]]}

The rules file handed to `llama-perplexity --tensor-variants` lists one exact
tensor name per line, so the loader never has to interpret the recipe.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any, Sequence

# Necessary to load the local gguf package
if "NO_LOCAL_GGUF" not in os.environ and (Path(__file__).parent.parent.parent.parent / 'gguf-py').exists():
    sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import gguf

logger = logging.getLogger("gguf-quant-mix")

MANIFEST = 'manifest.json'
VARIANTS = 'variants'
STATS = 'stats'

# types that need Hadamard-folded weights and model-level metadata, see llama_model_loader
UNSUPPORTED_TYPES = ('pq2_0', 'pq2_0m', 'ptq1_0')

TENSOR_RE = re.compile(r'blk\.(\d+)\.(.*)')

_RESULT_PATTERNS = {
    'kld':     re.compile(r'Mean\s+KLD:\s+([0-9.eE+-]+)'),
    'kld_unc': re.compile(r'Mean\s+KLD:\s+[0-9.eE+-]+\s+.\s+([0-9.eE+-]+)'),
    'ppl':     re.compile(r'Mean PPL\(Q\)\s*:\s+([0-9.eE+-]+)'),
    'ppl_unc': re.compile(r'Mean PPL\(Q\)\s*:\s+[0-9.eE+-]+\s+.\s+([0-9.eE+-]+)'),
    'same_top': re.compile(r'Same top p:\s+([0-9.eE+-]+)'),
}


def default_binary(name: str) -> Path:
    # this script lives in gguf-py/gguf/scripts, the build directory is next to gguf-py
    return Path(__file__).parent.parent.parent.parent / 'build' / 'bin' / name


def split_tensor_name(name: str) -> tuple[int | None, str]:
    m = TENSOR_RE.match(name)
    if m:
        return int(m.group(1)), m.group(2)
    return None, name


def mtp_layers(reader: gguf.GGUFReader) -> set[int]:
    """Layers of the MTP / NextN head: the last <arch>.nextn_predict_layers blocks, as llama_hparams::n_layer() counts them."""
    arch_field = reader.get_field(gguf.Keys.General.ARCHITECTURE)
    arch = arch_field.contents() if arch_field is not None else None
    if arch is None:
        return set()

    def value(key: str) -> int:
        field = reader.get_field(getattr(gguf.Keys.LLM, key).format(arch=arch))
        return int(field.contents()) if field is not None else 0

    n_blocks, n_nextn = value('BLOCK_COUNT'), value('NEXTN_PREDICT_LAYERS')
    if n_nextn <= 0 or n_nextn >= n_blocks:
        return set()
    return set(range(n_blocks - n_nextn, n_blocks))


def mtp_tensors(reader: gguf.GGUFReader) -> dict[str, str]:
    """Name -> type name of the MTP head tensors that llama-quantize could quantize."""
    mtp = mtp_layers(reader)
    return {t.name: t.tensor_type.name for t in reader.tensors
            if split_tensor_name(t.name)[0] in mtp and len(t.shape) > 1}


def variant_state(stats: Path, names: set[str], mtp: set[str]) -> str:
    """Why an existing variant has to be quantized again, '' when it can be kept."""
    try:
        rows = read_stats(stats)
    except (OSError, ValueError):
        return 'the stats are incomplete'
    if len(rows) != len(names) or {row['name'] for row in rows} != names:
        return 'the stats are incomplete'
    for row in rows:
        if row['name'] in mtp and is_quantized_type(row['type']):
            return 'the MTP head is quantized'
    return ''


def is_quantized_type(type_name: str) -> bool:
    """True for a block-quantized type, false for the plain float types. The name is case-insensitive."""
    name = type_name.upper()
    if name in ('F16', 'BF16', 'F32', 'F64'):
        return False
    if name not in gguf.constants.GGMLQuantizationType.__members__:
        raise ValueError(f'unknown tensor type "{type_name}"')
    return gguf.constants.GGML_QUANT_SIZES[gguf.constants.GGMLQuantizationType[name]][0] > 1


def parse_type_list(value: str) -> list[str]:
    types = [t.strip().lower() for t in value.split(',') if t.strip()]
    if not types:
        raise ValueError('no quantization types given')
    if len(set(types)) != len(types):
        raise ValueError(f'duplicate quantization types: {value}')
    for t in types:
        if t in UNSUPPORTED_TYPES:
            raise ValueError(f'type {t} needs Hadamard-folded weights and cannot be mixed')
    return types


# manifest


def read_stats(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, 'r', encoding='utf-8') as f:
        for n_line, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f'{path}:{n_line}: invalid JSON: {e}') from e
            if not isinstance(row, dict) or 'name' not in row:
                raise ValueError(f'{path}:{n_line}: not a tensor record')
            rows.append(row)
    return rows


def build_manifest(base: Path, types: Sequence[str], store: Path, imatrix: Path | None) -> dict[str, Any]:
    reader = gguf.GGUFReader(base, 'r')
    arch_field = reader.get_field(gguf.Keys.General.ARCHITECTURE)
    arch = arch_field.contents() if arch_field is not None else 'unknown'

    tensors: dict[str, dict[str, Any]] = {}
    for t in reader.tensors:
        layer, kind = split_tensor_name(t.name)
        tensors[t.name] = {
            'layer': layer,
            'kind': kind,
            'ne': [int(d) for d in t.shape],
            'n_elements': int(t.n_elements),
            'base_type': t.tensor_type.name,
            'base_bytes': int(t.n_bytes),
            'quantizable': False,
            'variants': {},
        }

    # the MTP head stays as it is in the model, it is never part of a mix
    mtp = mtp_layers(reader)

    for type_name in types:
        rows = read_stats(store / STATS / f'{type_name}.jsonl')
        seen = set()
        for row in rows:
            name = row['name']
            if name not in tensors:
                raise ValueError(f'{type_name}: tensor "{name}" is not in {base}')
            if name in seen:
                raise ValueError(f'{type_name}: tensor "{name}" appears twice in the stats')
            seen.add(name)
            tensors[name]['variants'][type_name] = {
                'type': row['type'],
                'bytes': int(row['bytes']),
                'quantized': bool(row['quantized']),
                'nmse': row['nmse'],
                'cos': row['cos'],
                'max_err': row['max_err'],
            }
            if tensors[name]['layer'] in mtp and is_quantized_type(row['type']):
                raise ValueError(f'{type_name}: the MTP tensor "{name}" is quantized, run prepare again')
            tensors[name]['quantizable'] = bool(row['quantizable']) and tensors[name]['layer'] not in mtp
        missing = set(tensors) - seen
        if missing:
            raise ValueError(f'{type_name}: {len(missing)} tensor(s) missing from the stats, e.g. {sorted(missing)[:3]}')

    return {
        'format': 1,
        'base': str(base.resolve()),
        'architecture': arch,
        'types': list(types),
        'imatrix': str(imatrix.resolve()) if imatrix is not None else None,
        'mtp_layers': sorted(mtp),
        'tensors': tensors,
    }


def load_manifest(store: Path) -> dict[str, Any]:
    with open(store / MANIFEST, 'r', encoding='utf-8') as f:
        manifest = json.load(f)
    if manifest.get('format') != 1:
        raise ValueError(f'{store / MANIFEST}: unsupported format {manifest.get("format")}')
    if 'mtp_layers' not in manifest:
        raise ValueError(f'{store / MANIFEST}: written by an older version, run prepare again')
    return manifest


def manifest_size(manifest: dict[str, Any]) -> dict[str, int]:
    """Size in bytes per type: the sum over all tensors of that type."""
    sizes: dict[str, int] = {}
    for tensor in manifest['tensors'].values():
        for type_name, variant in tensor['variants'].items():
            sizes[type_name] = sizes.get(type_name, 0) + variant['bytes']
    return sizes


# recipes


def load_recipes(path: Path) -> list[dict[str, Any]]:
    with open(path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    recipes = data['recipes'] if isinstance(data, dict) else data
    if not isinstance(recipes, list) or not recipes:
        raise ValueError(f'{path}: expected a non-empty list of recipes')

    seen = set()
    for recipe in recipes:
        rid = recipe.get('id')
        if not rid:
            raise ValueError(f'{path}: a recipe has no id')
        if rid in seen:
            raise ValueError(f'{path}: duplicate recipe id "{rid}"')
        seen.add(rid)
        if not isinstance(recipe.get('rules'), list) or not recipe['rules']:
            raise ValueError(f'{path}: recipe "{rid}" has no rules')
    return recipes


def resolve_recipe(manifest: dict[str, Any], recipe: dict[str, Any]) -> dict[str, str]:
    """Tensor name -> type, the first matching rule wins."""
    types = set(manifest['types'])
    compiled = []
    for pattern, type_name in recipe['rules']:
        if type_name not in types:
            raise ValueError(f'recipe "{recipe["id"]}": type "{type_name}" is not in the store (has: {sorted(types)})')
        try:
            compiled.append((re.compile(pattern), type_name))
        except re.error as e:
            raise ValueError(f'recipe "{recipe["id"]}": invalid pattern "{pattern}": {e}') from e

    selection: dict[str, str] = {}
    for name, tensor in manifest['tensors'].items():
        if not tensor['quantizable']:
            continue
        for regex, type_name in compiled:
            if regex.fullmatch(name):
                selection[name] = type_name
                break
        else:
            raise ValueError(f'recipe "{recipe["id"]}": no rule matches tensor "{name}"')
    return selection


def recipe_size(manifest: dict[str, Any], selection: dict[str, str]) -> int:
    total = 0
    for name, tensor in manifest['tensors'].items():
        if tensor['quantizable']:
            total += tensor['variants'][selection[name]]['bytes']
        else:
            # the loader reads it from the model file, whatever the variant files hold
            total += tensor['base_bytes']
    return total


def recipe_bpw(manifest: dict[str, Any], selection: dict[str, str]) -> float:
    total = recipe_size(manifest, selection)
    n_elements = sum(t['n_elements'] for t in manifest['tensors'].values())
    return 8.0 * total / n_elements if n_elements else 0.0


def render_rules(manifest: dict[str, Any], selection: dict[str, str], store: Path, rules_path: Path) -> None:
    """One exact tensor name per line, the file the loader reads."""
    # the loader resolves a relative path against the directory of the rules file, so write absolute paths
    store = store.resolve()
    lines = [
        '# generated by gguf_quant_mix.py, do not edit',
        '# <tensor name> <gguf file with that tensor>',
    ]
    for name, tensor in manifest['tensors'].items():
        # a tensor without a type of its own (norms, the MTP head, ...) stays in the model
        if not tensor['quantizable']:
            continue
        type_name = selection[name]
        lines.append(f'{name} {(store / VARIANTS / f"{type_name}.gguf").as_posix()}')

    with open(rules_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')


def parse_results(output: str) -> dict[str, float]:
    results = {}
    for key, pattern in _RESULT_PATTERNS.items():
        m = pattern.search(output)
        results[key] = float(m.group(1)) if m else float('nan')
    return results


# commands


def cmd_prepare(args: argparse.Namespace) -> int:
    base = args.base
    store = args.store
    types = parse_type_list(args.types)

    reader = gguf.GGUFReader(base, 'r')
    quantized = sorted({t.tensor_type.name for t in reader.tensors if is_quantized_type(t.tensor_type.name)})
    if quantized:
        raise ValueError(f'{base}: the base model must be unquantized, found tensors of type {quantized}')
    prism = [k for k in reader.fields if k.startswith('prism.hadamard.')]
    if prism:
        raise ValueError(f'{base}: Hadamard-folded models (prism.hadamard.*) are not supported')

    (store / VARIANTS).mkdir(parents=True, exist_ok=True)
    (store / STATS).mkdir(parents=True, exist_ok=True)

    # the MTP head is not quantized: llama-quantize keeps the type of the model for its tensors
    mtp = mtp_tensors(reader)
    mtp_names = set(mtp)
    pin = store / 'mtp-types.txt'
    if mtp:
        # llama-quantize searches the pattern anywhere in the name, so anchor it
        pin.write_text(''.join(f'^{re.escape(name)}$={type_name.lower()}\n' for name, type_name in mtp.items()), encoding='utf-8')
        logger.info('* MTP head: %d tensors of layer(s) %s keep the type of the model',
                    len(mtp), ', '.join(str(il) for il in sorted(mtp_layers(reader))))

    names = {t.name for t in reader.tensors}
    base_mtime = base.stat().st_mtime
    for type_name in types:
        variant = store / VARIANTS / f'{type_name}.gguf'
        stats = store / STATS / f'{type_name}.jsonl'

        reason = '--force' if args.force else ''
        if not reason and not (variant.exists() and stats.exists()):
            reason = 'missing'
        if not reason and (variant.stat().st_mtime < base_mtime or stats.stat().st_mtime < base_mtime):
            reason = 'older than the model'
        if not reason:
            reason = variant_state(stats, names, mtp_names)
        if not reason:
            logger.info('* %s: up to date, skipping', type_name)
            continue
        logger.info('* %s: %s, quantizing', type_name, reason)

        # write under a temporary name, a failed run must not leave a file that looks finished
        variant_tmp = variant.with_name(f'.{type_name}.gguf.tmp')
        stats_tmp = stats.with_name(f'.{type_name}.jsonl.tmp')
        for tmp in (variant_tmp, stats_tmp):
            tmp.unlink(missing_ok=True)

        cmd = [str(args.quantize), '--pure', '--tensor-stats', str(stats_tmp)]
        if mtp:
            cmd += ['--tensor-type-file', str(pin)]
        if args.imatrix is not None:
            cmd += ['--imatrix', str(args.imatrix)]
        # positional arguments: <input> <output> <type> [threads]
        cmd += [str(base), str(variant_tmp), type_name.upper()]
        if args.threads > 0:
            cmd += [str(args.threads)]

        logger.info('* %s: %s', type_name, ' '.join(shlex.quote(c) for c in cmd))
        try:
            subprocess.run(cmd, check=True)
        except subprocess.CalledProcessError:
            for tmp in (variant_tmp, stats_tmp):
                tmp.unlink(missing_ok=True)
            raise
        # the variant first: a crash between the two renames leaves the old stats, which makes the next run redo the type
        os.replace(variant_tmp, variant)
        os.replace(stats_tmp, stats)

    manifest = build_manifest(base, types, store, args.imatrix)
    with open(store / MANIFEST, 'w', encoding='utf-8') as f:
        json.dump(manifest, f, indent=1, sort_keys=True)

    sizes = manifest_size(manifest)
    n_elements = sum(t['n_elements'] for t in manifest['tensors'].values())
    n_quantizable = sum(1 for t in manifest['tensors'].values() if t['quantizable'])
    print(f'{len(manifest["tensors"])} tensors, {n_quantizable} quantizable, {n_elements} parameters')
    if manifest['mtp_layers']:
        print(f'MTP head (layer(s) {", ".join(str(il) for il in manifest["mtp_layers"])}) is not quantized')
    for type_name in types:
        size = sizes[type_name]
        print(f'  {type_name:>8}: {size / 2**20:10.2f} MiB  {8.0 * size / n_elements:6.3f} bpw')
    print(f'wrote {store / MANIFEST}')
    return 0


def cmd_size(args: argparse.Namespace) -> int:
    manifest = load_manifest(args.store)
    for recipe in load_recipes(args.recipes):
        selection = resolve_recipe(manifest, recipe)
        size = recipe_size(manifest, selection)
        used = sorted(set(selection.values()))
        print(f'{recipe["id"]}: {size / 2**20:.2f} MiB  {recipe_bpw(manifest, selection):.3f} bpw  types: {", ".join(used)}')
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    manifest = load_manifest(args.store)
    base = Path(manifest['base'])
    if not base.exists():
        raise ValueError(f'the base model {base} is gone, prepare the store again')

    recipes = load_recipes(args.recipes)

    done = set()
    if args.out.exists():
        with open(args.out, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line:
                    done.add(json.loads(line)['id'])

    rules_dir = args.rules_dir if args.rules_dir is not None else args.out.parent / (args.out.stem + '-rules')
    rules_dir.mkdir(parents=True, exist_ok=True)

    n_failed = 0
    for recipe in recipes:
        rid = recipe['id']
        if rid in done and not args.force:
            logger.info('* %s: already in %s, skipping', rid, args.out)
            continue

        selection = resolve_recipe(manifest, recipe)
        size = recipe_size(manifest, selection)
        if args.max_size is not None and size > args.max_size:
            logger.info('* %s: %.2f MiB is over the %.2f MiB limit, skipping', rid, size / 2**20, args.max_size / 2**20)
            continue

        rules_path = rules_dir / f'{rid}.txt'
        render_rules(manifest, selection, args.store, rules_path)

        cmd = [
            str(args.perplexity),
            '-m', str(base),
            '--tensor-variants', str(rules_path),
            '-f', str(args.file),
            '-c', str(args.ctx_size),
            '--chunks', str(args.chunks),
            '--kl-divergence',
            '--kl-divergence-base', str(args.logits),
        ]
        if args.no_mmap:
            cmd += ['--load-mode', 'none']
        if args.llama_args:
            cmd += shlex.split(args.llama_args)

        logger.info('* %s: %.2f MiB, %s', rid, size / 2**20, ' '.join(shlex.quote(c) for c in cmd))
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

        result: dict[str, Any] = {
            'id': rid,
            'bytes': size,
            'bpw': recipe_bpw(manifest, selection),
            'types': sorted(set(selection.values())),
            'rules': recipe['rules'],
            'returncode': proc.returncode,
        }
        result.update(parse_results(proc.stdout))

        if args.keep_logs:
            with open(rules_dir / f'{rid}.log', 'w', encoding='utf-8') as f:
                f.write(proc.stdout)

        with open(args.out, 'a', encoding='utf-8') as f:
            f.write(json.dumps(result) + '\n')

        if proc.returncode != 0 or result['kld'] != result['kld']:
            n_failed += 1
            logger.error('* %s: FAILED (exit code %d)', rid, proc.returncode)
            if not args.keep_logs:
                logger.error('%s', proc.stdout[-2000:])
        else:
            logger.info('* %s: KLD %.6f, PPL %.4f', rid, result['kld'], result['ppl'])

    return 1 if n_failed else 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare per-type tensor variants and evaluate per-tensor quantization mixes")
    sub = parser.add_subparsers(dest='command', required=True)

    p = sub.add_parser('prepare', help='quantize the model once per type and write the manifest')
    p.add_argument('--base', type=Path, required=True, help='unquantized GGUF model')
    p.add_argument('--store', type=Path, required=True, help='store directory to create')
    p.add_argument('--types', type=str, required=True, help='comma separated quantization types, e.g. q4_k,q5_k,q6_k')
    p.add_argument('--imatrix', type=Path, default=None, help='importance matrix for the types that need one')
    p.add_argument('--quantize', type=Path, default=default_binary('llama-quantize'), help='llama-quantize binary')
    p.add_argument('--threads', type=int, default=0, help='threads for llama-quantize, 0 for all')
    p.add_argument('--force', action='store_true', help='re-quantize types that are already up to date')
    p.set_defaults(func=cmd_prepare)

    p = sub.add_parser('size', help='print the size of each recipe without loading the model')
    p.add_argument('--store', type=Path, required=True)
    p.add_argument('--recipes', type=Path, required=True)
    p.set_defaults(func=cmd_size)

    p = sub.add_parser('run', help='evaluate recipes with llama-perplexity and append the results to a JSONL file')
    p.add_argument('--store', type=Path, required=True)
    p.add_argument('--recipes', type=Path, required=True)
    p.add_argument('--logits', type=Path, required=True, help='base logits written by llama-perplexity --save-all-logits')
    p.add_argument('--out', type=Path, required=True, help='JSONL results file, appended to')
    p.add_argument('--file', type=Path, required=True, help='text file the base logits were computed on')
    p.add_argument('--ctx-size', type=int, default=512, help='context size the base logits were computed with')
    p.add_argument('--chunks', type=int, default=-1, help='number of chunks, -1 for all in the logits file')
    p.add_argument('--max-size', type=int, default=None, help='skip recipes larger than this many bytes')
    p.add_argument('--perplexity', type=Path, default=default_binary('llama-perplexity'), help='llama-perplexity binary')
    p.add_argument('--rules-dir', type=Path, default=None, help='where to write the rules files (default: next to --out)')
    p.add_argument('--llama-args', type=str, default='', help='extra llama-perplexity arguments, e.g. "-ngl 99"')
    p.add_argument('--no-mmap', action='store_true', help='load without mmap')
    p.add_argument('--keep-logs', action='store_true', help='keep the llama-perplexity output next to the rules')
    p.add_argument('--force', action='store_true', help='re-run recipes that already have a result')
    p.set_defaults(func=cmd_run)

    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

    try:
        sys.exit(args.func(args))
    except (ValueError, OSError, subprocess.CalledProcessError) as e:
        logger.error('%s', e)
        sys.exit(1)


if __name__ == '__main__':
    main()
