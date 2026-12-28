#!/usr/bin/env python3
from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

# Necessary to load the local gguf package
if "NO_LOCAL_GGUF" not in os.environ and (Path(__file__).parent.parent.parent.parent / 'gguf-py').exists():
    sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import gguf
from gguf.hadamard_fold import (
    DEFAULT_BLOCK_SIZE,
    HadamardFoldError,
    fold_gguf,
)

logger = logging.getLogger("gguf-hadamard-fold")


def read_pattern_file(path: Path) -> list[str]:
    with open(path, "r", encoding="utf-8") as f:
        return f.read().splitlines()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fold matmul weights of a BF16/F16 GGUF with a block Walsh-Hadamard rotation "
                    "and write the prism.hadamard.* metadata set, ready for ternary quantization "
                    "(llama-quantize --tensor-type-file <name>=ptq1_0)")
    parser.add_argument("input", type=Path, help="GGUF format model input filename (BF16/F16); "
                                                 "a split first shard folds to a split output "
                                                 "(or folds in place with --in-place)")
    parser.add_argument("extra", nargs="*", metavar="OUTPUT|PATTERN",
                        help="output filename followed by the tensor selection patterns "
                             "(exact name or regex, same entry format as llama-quantize "
                             "--tensor-type-file); a split input writes OUTPUT-00001-of-NNNNN.gguf "
                             "style shards; with --in-place only the patterns are given")
    parser.add_argument("--tensor-type-file", type=Path, metavar="FILE",
                        help="file with one selection entry per line, in the --tensor-type-file format; "
                             "the =type part of each entry is ignored")
    parser.add_argument("--block-size", type=int, default=DEFAULT_BLOCK_SIZE,
                        help=f"FWHT block size, a power of two dividing every folded input dimension "
                             f"(default {DEFAULT_BLOCK_SIZE}; no padding is applied)")
    parser.add_argument("--sign-mode", choices=("identity", "explicit"), default="identity",
                        help="identity: no sign compensation (pure rotation); "
                             "explicit: compute and record per-width +/-1 sign vectors")
    parser.add_argument("--seed", type=int, default=0,
                        help="seed for the deterministic sign vectors in --sign-mode explicit")
    parser.add_argument("--signs-json", type=Path, metavar="FILE",
                        help="explicit per-width sign table {\"512\": [1, -1, ...]}; "
                             "replaces the computed vectors of --sign-mode explicit")
    parser.add_argument("--fold-embedding", action="store_true",
                        help="fold token_embd.weight as an inverse-after-lookup latent table; "
                             "sets tied_output=true and version 2 when output.weight is absent")
    parser.add_argument("--in-place", action="store_true",
                        help="fold a split model in place: rewrite the first shard with the "
                             "prism.hadamard.* metadata and patch the tensor bytes inside "
                             "shards 2..N; needs no output filename")
    parser.add_argument("--gdn-v-grouped", action="store_true",
                        help="declare the GDN ssm_out projection kept in grouped V head order")
    parser.add_argument("--verbose", action="store_true", help="Increase output verbosity")
    args = parser.parse_args()

    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO)

    if args.in_place:
        args.output = None
        patterns = list(args.extra)
        filenames = [p for p in patterns if p.lower().endswith(".gguf")]
        if filenames:
            parser.error(f"--in-place folds the input shards in place; unexpected filename(s) {filenames}")
    else:
        if not args.extra:
            parser.error("an output filename is required (or use --in-place on a split)")
        args.output = Path(args.extra[0])
        patterns = [str(p) for p in args.extra[1:]]
    if args.tensor_type_file:
        patterns.extend(read_pattern_file(args.tensor_type_file))
    if not patterns:
        parser.error("no tensor selection patterns given (positional patterns or --tensor-type-file)")

    try:
        result = fold_gguf(
            args.input,
            args.output,
            patterns,
            block_size=args.block_size,
            sign_mode=args.sign_mode,
            seed=args.seed,
            signs_json=args.signs_json,
            fold_embedding=args.fold_embedding,
            gdn_v_grouped=args.gdn_v_grouped,
            in_place=args.in_place,
        )
    except HadamardFoldError as e:
        logger.error("%s", e)
        sys.exit(1)

    if args.in_place:
        logger.info("Folded %s in place: version=%d, %d folded weight(s), %d inverse-lookup",
                    args.input, result.version, len(result.weight_names), len(result.inverse_weight_names))
    else:
        logger.info("Wrote %s: version=%d, %d folded weight(s), %d inverse-lookup",
                    args.output, result.version, len(result.weight_names), len(result.inverse_weight_names))


if __name__ == "__main__":
    main()
