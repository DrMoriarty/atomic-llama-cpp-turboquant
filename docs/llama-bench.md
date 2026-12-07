# llama-bench measurement methodology (TurboQuant fork)

How `llama-bench` measures t/s, why its numbers can disagree with `llama-cli` or
`llama-server`, and how to run it so the numbers mean what you think they mean.

Verified on 2026-12-07 on a local AMD RADV POLARIS10 Vulkan box
(RX 580-class, model Qwen3.5-4B-Q4_K_M unless noted).

## Table of contents

- [How llama-bench measures](#how-llama-bench-measures)
- [The pp+tg blend pitfall](#the-pp-tg-blend-pitfall)
- [Why bench and llama-cli disagree](#why-bench-and-llama-cli-disagree)
- [Bench-only slowdown after full-outputs prefill](#bench-only-slowdown-after-full-outputs-prefill)
- [Recipes](#recipes)

## How llama-bench measures

Facts that hold for any test instance (`-p`, `-n`, `-d`, `-ngl`, ...):

- The KV context is sized for the test, not for your `-c`:
  `cparams.n_ctx = n_prompt + std::max(n_gen + n_depth, n_gen_warmup)`
  (`tools/llama-bench/llama-bench.cpp` around line 1452). A `-p 512 -n 128`
  run therefore runs a much smaller cache than a `llama-cli -c 8192` run.
- Defaults differ from typical cli/server usage: `-ctk f16 -ctv f16`
  (llama-bench.cpp:467-468), `-b 2048 -ub 512`, `-fa auto`, `-t` unset. If you
  usually run with `q4_0`, `turboN` or `-t 8`, the bench defaults will not
  measure the configuration you care about.
- `test_gen` does not sample: each decode step gets a fixed random token
  (deterministic per seed), `llama_decode` of a single-token batch, then
  `llama_synchronize` (llama-bench.cpp:2421-2439). `llama-server` runs a full
  sampler chain per token instead, which makes the server slower, not faster,
  than the bench for the same generation work.
- `test_prompt` decodes the whole prompt as one batch with every token an
  output (all-positions logits), which is a different prefill shape from
  `llama-cli`'s chunked `-ub 512` prefill.
- Timing: `get_ts()` is `1e9 * n_tokens / t` with
  `n_tokens = n_gen > 0 ? n_gen : n_prompt` (llama-bench.cpp:1736-1742).

## The pp+tg blend pitfall

Semantics depend on the build:

- Current builds (after `e8cfd9718`, feature task #8f7c2d86): for a prompt+gen
  test the prompt is only an untimed cache fill and the reported t/s covers the
  generation loop alone (`tg` is pure generation speed; llama-bench.cpp:2742).
  `pp` tests are unchanged.
- Pre-fix builds: one timer was started before `test_prompt` and stopped after
  `test_gen`, and `get_ts()` divided `(n_prompt + n_gen)` by that total
  (llama-bench.cpp:2721-2752 in the old code). With the defaults
  `-p 512 -n 128`, the printed `tg128` was a pp+tg blend, not generation speed.
  Example from the same hardware: bench printed `pp512 = 392.06` and
  `tg128 = 20.25` while `llama-cli` with the same flags reported 44.7 t/s.

Workaround on a pre-fix build, interpreting a blended `tgN`:

```
true_gen_t/s = n_gen / (total_time - n_prompt / pp_ts)
```

where `total_time = (n_prompt + n_gen) / blended_tgN` and `pp_ts` comes from a
separate `-p N -n 0` run. You can also sidestep the blend entirely with
`-p 0 -n 128` (no prompt) or `-d`-based cache fill (see Recipes).

Check which semantics you have: run the same instance twice with `-p 512,128`
and `-p 0,128` style instances, or simply look for the commit
`e8cfd9718` in your build's history.

## Why bench and llama-cli disagree

Numbers with matched flags are required before comparing. The verified
example, model Qwen3.5-4B-Q4_K_M, `llama-cli` flags:
`-fa on -b 2048 -ub 512 --jinja -np 1 -t 8 -ctk q4_0 -ctv q4_0 -c 8192`:

| measurement                                             | value      | note                              |
|---------------------------------------------------------|------------|-----------------------------------|
| `llama-cli` generation                                   | 44.7 t/s   | sampling on, -c 8192              |
| bench (pre-fix) `-p 512 -n 128`                          | tg128 20.25| pp+tg blend; true gen ~4.2 (below)|
| bench `-p 0 -n 128`                                      | 46.24 t/s  | pure generation, empty cache      |
| bench `-p 0 -d 512 -n 128`                               | 44.58 t/s  | pure gen at 512-token KV fill     |
| bench `-p 512 -n 128 -ub 256`                            | 46.22 t/s  | blend on pre-fix; true gen ~10    |

There are three real discrepancies even when flags match:

1. Context size: bench allocates `n_prompt + max(n_gen + n_depth, n_gen_warmup)`
   (1452), cli allocates `-c`. MoE cache-aware fit and repack decisions depend
   on context size, so a small bench fit can select a slower path (see task
   #f6302832).
2. Sampling: bench uses fixed random tokens with no sampler (2421-2439);
   the server runs a full sampler chain per token.
3. Prefill shape: bench's full-outputs single-batch prefill vs chunked `-ub`.

## Bench-only slowdown after full-outputs prefill

Open issue, not yet root-caused (ruled out: FA, `GGML_VK_DISABLE_ASYNC`,
graph optimize, threads). In pre-fix builds, after `test_prompt` decodes the
prompt as one all-outputs batch, the following single-token decode loop runs
4-18x slower than generation after a `llama_state_seq_set_data` restore or
with no prefill at all:

| model                                    | bench run                       | result                  |
|------------------------------------------|---------------------------------|-------------------------|
| Qwen3.5-4B-Q4_K_M                        | `-p 512 -n 128`                 | tg128 20.25, true gen 4.2|
| Qwen3.5-4B-Q4_K_M                        | `-p 0 -n 128`                   | 46.24                   |
| Qwen3.5-4B-Q4_K_M                        | `-p 0 -d 512 -n 128`            | 44.58                   |
| Qwen3.5-4B-Q4_K_M                        | `-p 512 -n 128 -ub 256`         | 46.22 (blend; true gen ~10) |
| Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf    | `-p 128 -n 64`                  | tg64 8.67; cli 4.8 t/s  |
| Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf    | `-p 0 -d 256 -n 64 -ctk q4_0 -ctv q4_0` | 12.09           |

Until this is fixed, prefer `-p 0 -d <fill> -n N` for generation
measurements.

## Recipes

How to measure honestly:

- Pure prefill: `-p 512 -n 0`.
- Pure generation at a given KV fill: `-p 0 -d 512 -n 128`. The depth prefill
  is untimed and the state is cached across repetitions, so the reported t/s
  is the generation loop only.
- Always pass the same `-ctk`/`-ctv`, `-b`/`-ub`, `-t`, `-fa` as the
  `llama-cli`/`llama-server` invocation you are comparing against.
- Use `-r 5` (default) and report `pp` and `tg` separately; never average
  them into one number.
- Remember the TURBO environment knobs: `TURBO_AUTO_ASYMMETRIC` (default 1)
  can silently change the effective cache types for large-GQA models; check
  the effective type in the bench output.
- On this class of GPU, low and noisy t/s can also be a memory-clock problem;
  force high MCLK (`power_dpm_force_performance_level=high`) before drawing
  conclusions (see task #2c9231a2).

See also `tools/llama-bench/README.md` for the tool's own usage and output
formats.
