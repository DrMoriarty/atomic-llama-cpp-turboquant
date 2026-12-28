# Per-tensor quantization mix search

Find the mix of quantization types per tensor that minimizes size and KLD under a size budget, without writing one GGUF per combination.

The model is quantized once per type. A combination is then loaded straight from those files: every tensor is read from the file that holds the wanted type. No intermediate GGUF is written, so nothing is quantized twice.

## Store

```
<store>/
  manifest.json            # per tensor and type: size, nmse, cos, max_err
  variants/<type>.gguf     # one file per type, the whole model in that type
  stats/<type>.jsonl       # output of llama-quantize --tensor-stats
```

```sh
python gguf-py/gguf/scripts/gguf_quant_mix.py prepare \
    --base model-f16.gguf --store store --types q4_k,q5_k,q6_k,q8_0 [--imatrix model.imatrix] [--threads 16]
```

- The base model must be unquantized (F16/BF16/F32).
- Each type is quantized with `llama-quantize --pure`. A type is skipped when its files are newer than the base model, its stats list every tensor and the MTP head is not quantized; otherwise it is quantized again, use `--force` to redo it anyway. Files are written under a temporary name, so a failed run leaves no half-finished variant.
- The MTP / NextN head is not quantized. It is the last `<arch>.nextn_predict_layers` blocks of the model: its tensors keep the type of the model, recipes never name them, and they are loaded from the model file. A model whose `nextn_predict_layers` is repurposed for a router layer is treated the same way.
- `PQ2_0`, `PQ2_0M` and `PTQ1_0` are refused: they need Hadamard-folded weights and model-level metadata, which cannot be mixed per tensor.
- A Hadamard-folded base works as the base model: the fold is model level, so the variants carry the same `prism.hadamard.*` keys as the model (a mismatched variant file is refused, see below). The fold is written by `gguf_hadamard_fold` for the archs verified to apply the activation transform on every folded weight: llama, qwen3, qwen3moe, qwen35, qwen35moe, qwen3next, lfm3, dflash and flint.
- `--imatrix` is passed to every type. A matrix without `token_embd.weight` or `output.weight` works: `llama-imatrix` collects them only with `--process-output`, and without that entry the tensor is quantized with uniform weights and a warning.
- The store takes the sum of the variant files on disk. Only the small tensors that are never quantized are duplicated.

`manifest.json` holds `mtp_layers` and one entry per tensor: `layer` (block number or `null`), `kind`, `ne`, `n_elements`, `base_type`, `base_bytes`, `quantizable`, and `variants.<type>` with `type`, `bytes`, `quantized`, `nmse`, `cos`, `max_err`.

## Recipes

A recipe is a list of `[pattern, type]` rules. The first rule whose pattern matches the full tensor name (`re.fullmatch`) wins, so list the exceptions first and end with a catch-all. Every quantizable tensor must be matched.

```json
[
  {"id": "r1", "rules": [["blk\\.[0-9]+\\.ffn_down\\.weight", "q6_k"], ["blk\\.[0-3]\\..*", "q8_0"], [".*", "q4_k"]]},
  {"id": "r2", "rules": [["token_embd\\.weight", "q8_0"], [".*", "q4_k"]]}
]
```

## Evaluate

```sh
# size only, no model load
python gguf-py/gguf/scripts/gguf_quant_mix.py size --store store --recipes recipes.json

# size and KLD against the base logits
python gguf-py/gguf/scripts/gguf_quant_mix.py run --store store --recipes recipes.json \
    --logits base.bin --file wiki.test.raw --ctx-size 512 --chunks 4 --llama-args "-ngl 99" \
    --out results.jsonl [--max-size 1500000000] [--no-mmap] [--force]
```

`base.bin` is written once with the unquantized model:

```sh
llama-perplexity -m model-f16.gguf -f wiki.test.raw -c 512 --chunks 4 --save-all-logits base.bin
```

For every recipe `run` writes a rules file, starts `llama-perplexity -m <base> --tensor-variants <rules> --kl-divergence --kl-divergence-base <logits>` and appends one line to the results file: `id`, `bytes`, `bpw`, `types`, `rules`, `kld`, `kld_unc`, `ppl`, `ppl_unc`, `same_top`, `returncode`. Recipes that already have a line are skipped, so an interrupted run resumes. `--max-size` skips recipes over a budget without loading them.

## Loading a mix by hand

`--tensor-variants FILE` is a common option, so any tool that loads a model (`llama-perplexity`, `llama-bench`, `llama-cli`) can load a mix. The file has one rule per line, the first matching rule wins:

```
# <tensor name pattern> <gguf file>
blk.0.attn_q.weight variants/q8_0.gguf
blk\.[0-9]+\.ffn_down\.weight variants/q6_k.gguf
```

- A pattern without regex syntax is an exact tensor name, anything else is a `std::regex` matched against the full name.
- A relative file path is resolved against the directory of the rules file. The rules file written by `run` uses absolute paths.
- Tensors without a rule stay in the model file.
- A tensor must exist in the variant file with the same shape. A `X.scale` or `X.input_scale` tensor follows its weight `X.weight`: it is taken from the same file as the weight, or dropped when that file has none.
- The load fails when a variant file is a split, has another architecture, has `prism.hadamard.*` keys that differ from the model, or holds `PQ2_0`/`PTQ1_0`/`PQ2_0M`.
- With mmap only the byte ranges of the tensors in use are prefetched, not the whole files.

## Per-tensor error

`llama-quantize --tensor-stats FILE` writes one JSON line per tensor: `name`, `type`, `ne`, `n_elements`, `bytes`, `quantizable`, `quantized`, `nmse`, `cos`, `max_err`.

- `nmse` is the squared error divided by the squared norm of the source tensor, `cos` the cosine to it, `max_err` the largest absolute difference.
- The comparison is made in the basis of the source tensor: the dequantization of `TQ3_1S`/`TQ4_1S` and `Q8_CR`/`Q5_CR`/`Q6_CR` undoes their rotation.
- The error is not weighted by the importance matrix, even for types quantized with one.
- Tensors copied without quantization are listed too, with zero error.

## Limits

- The rules apply to the main model. A draft model loaded for speculative decoding does not inherit them.
- A variant file is a single GGUF with the tensor names and shapes of the model.
- The MoE inventory of the automatic memory fit (`--moe-cache`) reads the tensor types of the model file, not of the variants.
- `llama_model_params.tensor_variants` and `llama_model_quantize_params.tensor_stats` are new fields at the end of the structs (ABI change).

## Tests

```sh
build/bin/test-tensor-variants
python gguf-py/tests/test_quant_mix.py
```
