#!/usr/bin/env python3
from __future__ import annotations

import argparse
import logging
import os
import re
import sys
from pathlib import Path
from typing import Sequence

# Necessary to load the local gguf package
if "NO_LOCAL_GGUF" not in os.environ and (Path(__file__).parent.parent.parent.parent / 'gguf-py').exists():
    sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import gguf
from gguf.gguf_reader import GGUFReader, ReaderTensor

logger = logging.getLogger("gguf-tensor-swap")


def tensor_matches(name: str, patterns: Sequence[re.Pattern[str]], invert: bool = False) -> bool:
    hit = any(p.fullmatch(name) for p in patterns)
    return not hit if invert else hit


def build_swap_plan(base: GGUFReader, alt: GGUFReader, alt_path: Path | str, patterns: Sequence[str], invert: bool) -> list[tuple[GGUFReader, ReaderTensor]]:
    # One entry per tensor of base, in output order: (source reader, tensor)
    alt_tensors = {t.name: t for t in alt.tensors}
    # The standard '.weight' suffix may be omitted in patterns, so
    # 'blk.[0-9]+.attn_q' matches 'blk.3.attn_q.weight' but not 'blk.3.attn_qkv.weight'
    patterns_c = [re.compile(f'(?:{p})(?:\\.weight)?') for p in patterns]

    plan: list[tuple[GGUFReader, ReaderTensor]] = []
    for tensor in base.tensors:
        if not tensor_matches(tensor.name, patterns_c, invert):
            plan.append((base, tensor))
            continue
        if tensor.name not in alt_tensors:
            raise ValueError(f'Tensor "{tensor.name}" selected for swap but not found in {alt_path}')
        other = alt_tensors[tensor.name]
        if list(tensor.shape) != list(other.shape):
            raise ValueError(
                f'Tensor "{tensor.name}" shape mismatch: {list(tensor.shape)} in base, '
                f'{list(other.shape)} in {alt_path}'
            )
        plan.append((alt, other))

    if all(src is base for src, _ in plan):
        raise ValueError('No tensors match the given pattern(s)')

    return plan


def swap_tensors(
    base_path: Path | str, alt_path: Path | str, output_path: Path | str,
    patterns: Sequence[str], invert: bool = False,
) -> list[str]:
    # Build a mixed GGUF: all tensors come byte-for-byte from base, the
    # selected ones come byte-for-byte from alt. Metadata comes from base.
    base = gguf.GGUFReader(base_path, 'r')
    alt = gguf.GGUFReader(alt_path, 'r')

    if base.endianess != alt.endianess:
        raise ValueError('Base and alternative files have different byte order')

    plan = build_swap_plan(base, alt, alt_path, patterns, invert)
    swapped_names = [tensor.name for src, tensor in plan if src is alt]
    logger.info(f'* Swapping {len(swapped_names)}/{len(base.tensors)} tensors from {alt_path}')

    arch_field = base.get_field(gguf.Keys.General.ARCHITECTURE)
    writer = gguf.GGUFWriter(output_path, arch=arch_field.contents() if arch_field else 'gguf', endianess=base.endianess)

    alignment = base.get_field(gguf.Keys.General.ALIGNMENT)
    if alignment is not None:
        writer.data_alignment = int(alignment.contents())

    for field in base.fields.values():
        # Suppress virtual fields and fields written by GGUFWriter
        if field.name == gguf.Keys.General.ARCHITECTURE or field.name.startswith('GGUF.'):
            continue

        val_type = field.types[0]
        sub_type = field.types[-1] if val_type == gguf.GGUFValueType.ARRAY else None
        writer.add_key_value(field.name, field.contents(), val_type, sub_type=sub_type)

    # Tensor info comes from whichever file provides the raw bytes
    for src, tensor in plan:
        writer.add_tensor_info(tensor.name, tensor.data.shape, tensor.data.dtype, tensor.data.nbytes, tensor.tensor_type)

    total_bytes = sum(tensor.n_bytes for _, tensor in plan)
    from tqdm import tqdm

    bar = tqdm(desc="Writing", total=total_bytes, unit="byte", unit_scale=True)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()

    for src, tensor in plan:
        writer.write_tensor_data(tensor.data, tensor_endianess=src.endianess)
        bar.update(tensor.n_bytes)

    writer.close()
    bar.close()

    return swapped_names


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a mixed GGUF: copy base tensors byte-for-byte, take selected ones from an alternative file")
    parser.add_argument("base",    type=Path, help="GGUF file providing all metadata and the default tensor bytes")
    parser.add_argument("alt",     type=Path, help="GGUF file providing the raw bytes of the selected tensors")
    parser.add_argument("output",  type=Path, help="GGUF format model output filename")
    parser.add_argument("--tensors", action="append", required=True, type=str,
                        help="Comma separated tensor names or regex patterns, full-name match; the standard '.weight' suffix may be omitted", metavar='"blk.[0-9]+.attn_q,tok_embd"')
    parser.add_argument("--invert", action="store_true", help="Swap all tensors EXCEPT the ones matching --tensors")
    parser.add_argument("--verbose", action="store_true", help="Increase output verbosity")
    args = parser.parse_args(None if len(sys.argv) > 2 else ["--help"])

    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO)

    patterns: list[str] = []
    for chunk in args.tensors:
        patterns.extend(p for p in (s.strip() for s in chunk.split(',')) if p)

    swap_tensors(args.base, args.alt, args.output, patterns, invert=args.invert)


if __name__ == '__main__':
    main()
