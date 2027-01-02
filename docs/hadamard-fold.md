# Hadamard fold (prism.hadamard)

The Prism types `PTQ1_0`, `PQ2_0` and `PQ2_0M` quantize weight blocks in a rotated
domain: at load time the runtime applies the normalized block Walsh-Hadamard transform
`H * (D * x)` to the activations of every weight listed in the `prism.hadamard.weight_names`
metadata, so the weights stored in the file must be pre-folded:

    W_f = W * D * H          (per block of block_size inputs)

with the +1/-1 sign vector `D` (identity in the common case) and the normalized
Sylvester-Hadamard `H`. Because `H * H = I` and `D * D = I`, the runtime pair
`W_f * (H * (D * x)) = W * x` computes the original matmul.

The metadata set is:

| key | meaning |
|-----|---------|
| `prism.hadamard.version` | 1, or 2 with `tied_output` |
| `prism.hadamard.tied_output` | the token embedding is a tied latent head |
| `prism.hadamard.block_size` | FWHT block size, power of two |
| `prism.hadamard.transform` | always `normalized-sylvester-walsh-hadamard` |
| `prism.hadamard.axis` | always `input-last-dimension` |
| `prism.hadamard.sign_mode` | `identity` or `explicit` |
| `prism.hadamard.sign_widths` / `sign_values` | the per-width sign table, `explicit` only |
| `prism.hadamard.weight_names` | the folded weights |
| `prism.hadamard.inverse_weight_names` | latent tables folded for inverse-after-lookup |
| `prism.hadamard.gdn_v_grouped` | the GDN `ssm_out` projection kept in grouped V head order |

Two ways to produce it:

## gguf_hadamard_fold (Python)

`gguf_hadamard_fold` rewrites a BF16/F16/F32 GGUF (single file or split) into a folded
copy that carries the `prism.hadamard.*` set, leaving the input untouched. Quantize the
copy afterwards:

```bash
python3 -m gguf.scripts.gguf_hadamard_fold model-bf16.gguf model-folded.gguf \
    'blk\..*\.ffn_(gate|up|down)_exps' --block-size 512 --sign-mode identity
llama-quantize model-folded.gguf model-ptq1_0.gguf --tensor-type-file ternary-types.txt
```

Supports both sign modes, `--fold-embedding`, `--in-place` split folding and an explicit
sign table via `--signs-json`.

## llama-quantize --fold (one-shot)

`llama-quantize --fold` folds the selected weights in memory right before they are
quantized and writes the `prism.hadamard.*` set into the output, so no fold copy is
needed:

```bash
llama-quantize --fold='blk\..*\.ffn_(gate|up|down)_exps' \
    model-bf16.gguf model-ptq1_0.gguf --tensor-type-file ternary-types.txt
```

- `--fold=P1,P2,...` takes comma-separated regexes in the `--tensor-type-file` name
  format; bare `--fold` folds every foldable weight. Weights that match a pattern but
  are not on a verified Hadamard-aware matmul path (norms, biases) are skipped with a
  warning.
- `--fold-block-size n` (default 512) is the FWHT block size; it must be a power of two
  dividing every folded input dimension (no padding is applied). One run writes one
  `prism.hadamard.block_size` for all folded tensors, so the block size must divide
  `ne[0]` of EVERY folded tensor. For example, gemma4 expert sets contain both
  `ffn_down_exps` (ne[0]=704 = 2^6*11) and `ffn_gate_up_exps` (ne[0]=2816 = 2^8*11),
  so folding the full expert pattern limits the block size to 64; 256 is only usable
  when the fold pattern covers `ffn_gate_up_exps` alone.
- `--fold-embedding` also folds `token_embd.weight` as an inverse-after-lookup latent
  table (sets `tied_output=true` and version 2 when `output.weight` is absent).
- `--fold-gdn-v-grouped` declares the GDN `ssm_out` projection kept in grouped V head
  order.
- Only identity signs are supported; for explicit sign vectors use `gguf_hadamard_fold`.
- Input that already carries `prism.hadamard.*` metadata is refused before any work
  starts: folding a folded model would corrupt it.
- Works for single files and splits (all shards); with `--keep-split` the metadata set
  is written into the first output shard. The source is never modified and no temporary
  fold files are created.
- Only the archs the runtime verified to apply the activation transform on every folded
  weight are accepted: llama, qwen3, qwen3moe, qwen35, qwen35moe, qwen3next, lfm3,
  dflash, flint and gemma4.

The fold reproduces the `gguf_hadamard_fold` arithmetic (f64 FWHT, BF16/F16/F32
round-to-nearest-even storage), so for the same selection, block size and signs the
one-shot output is byte-identical to the two-step path.

## --fold and the imatrix

`--fold` passes the importance matrix through unchanged, which matches the two-step
pipeline that also quantizes the folded copy with an imatrix computed on the unfolded
source. Be aware of the limitation: the rotation permutes the input dimensions, so
per-column importance of the unfolded weight does not describe the rotated columns the
quantizer sees. Because the Hadamard block mixes all inputs of a block equally, a
per-column importance matrix computed on a folded copy is the better input for the
Prism types; an imatrix computed on the unfolded source stays useful mainly for the
non-folded tensors. llama-quantize logs a warning when `--fold` and `--imatrix` are
combined.
