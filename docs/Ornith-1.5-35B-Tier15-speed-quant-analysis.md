# Ornith-1.5-35B-A3B: Tier15-speed - ranking of quantization "under-/over-shoot" of tensors

Date: 2025-12-04. Without KLD runs: only comparison of tensor data against bf16 original
weighted by imatrix, plus a comparison of types across the Tier6..Tier15 ladder.

## Sources and method

- Target: `Ornith-1.5-35B-A3B-i-Tier15-speed.gguf` (753 tensors, ~10.47 GB)
- Reference: `Ornith-1.5-35B-BF16.gguf` (bf16 original, 71 GB)
- Importance: `Ornith-1.5-35B-A3B-imatrix.gguf` (510 tensors with `in_sum2`/`counts`)
- Types of the same tensors: Tier6..Tier15 (+ `-speed`, non-speed T7/T11/T13/T14/T15) - metadata only
- Ladder KLD (from `*.gguf-ppl-report.txt`): T6s 0.034, T7 0.044, T8s 0.052, T9s 0.062,
  T10s 0.089, T11s 0.123, T11 0.132, T12s 0.146, T13s 0.296, T13 0.305, T14 0.399,
  T15 0.466, **T15s 0.505**. Biggest steps: T12->T13 (+0.150) and T14->T15 (+0.106).

Metric (per tensor, over all elements):
- weighted NRMSE: `sqrt( sum_i w_i (q_i - b_i)^2 / sum_i w_i b_i^2 )`,
  weights `w_i = in_sum2_i / counts_i` (mean square of activations), broadcast by tensor dims;
- weighted cosine `cos_w` (same weights);
- unweighted NRMSE for the 13 tensors without imatrix (output, token_embd, nextn.eh_proj,
  blk.40.* and attn tensors of layers without qkv fusion - see CSV).

Dequantization of Tier15 types (Q2_K..Q6_K, Q8_0, IQ1_S) - via exported
`dequantize_row_*` from the built `libggml-base.so` (ctypes), bf16 original - read
directly from the file. Full table: `Ornith-1.5-35B-Tier15-speed-tensor-analysis.csv`
(430 tensors with imatrix + type columns Tier6..Tier15).

## Summary by component

| component | n | total MB | error range (nrmse_w) | types in T15s |
|---|---|---|---|---|
| ffn_down_exps | 40 | 3568 | 0.124 - 0.268 | Q2_K (32), Q3_K (8) |
| ffn_gate_exps | 40 | 2272 | 0.272 - 0.506 | IQ1_S (32), Q2_K (8) |
| ffn_up_exps | 40 | 2272 | 0.272 - 0.498 | IQ1_S (32), Q2_K (8) |
| attn_qkv | 30 | 206 | 0.149 - 0.161 | Q3_K |
| ssm_out | 30 | 103 | 0.150 - 0.172 | Q3_K |
| attn_gate | 30 | 165 | 0.036 - 0.039 | Q5_K |
| attn_q | 10 | 69 | 0.155 - 0.158 | Q3_K |
| attn_output | 10 | 45 | 0.076 - 0.083 | Q4_K |
| ffn_down_shexp | 40 | 42.5 | 0.0055 - 0.0075 | Q8_0 |
| ffn_gate_shexp | 40 | 34.8 | 0.0055 - 0.022 | Q6_K (32), Q8_0 (8) |
| ffn_up_shexp | 40 | 34.8 | 0.0058 - 0.020 | Q6_K (32), Q8_0 (8) |
| attn_v | 10 | 6.9 | 0.039 - 0.048 | Q5_K |
| attn_k | 10 | 4.3 | 0.156 - 0.184 | Q3_K |
| ssm_alpha / ssm_beta | 30+30 | 1.6 | 0.147 - 0.191 | Q3_K |
| output.weight | 1 | 272.8 | 0.074 (unweighted) | Q4_K |
| token_embd.weight | 1 | 272.8 | 0.072 (unweighted) | Q4_K |

Map by layers (gate/up/down exps):
- layers 0-3 and 36-39 (8 pcs): gate/up Q2_K (err ~0.273), down Q3_K (err ~0.145)
- layers 4-35 (32 pcs): gate/up **IQ1_S (err ~0.49, cos ~0.888)**, down Q2_K (err ~0.266)
- layer 40 (nextn/MTP): one-off set Q4_K/Q6_K/Q8_0

## Where the ladder "over-tightened" (dynamics by tiers)

Type of the same tensor in tiers:

| tensor | T6s | T7 | T8s | T10s | T12s | T13 | T14 | T15 | T15s |
|---|---|---|---|---|---|---|---|---|---|
| blk.0.ffn_gate_exps | Q5_K | IQ4_NL | Q4_K | Q3_K | Q3_K | IQ2_S | Q2_K | Q2_K | Q2_K |
| blk.20.ffn_gate_exps | Q4_K | IQ4_NL | Q3_K | Q3_K | Q2_K | IQ2_S | IQ1_M | IQ1_M | **IQ1_S** |
| blk.33.ffn_gate_exps | Q4_K | IQ4_NL | Q4_K | Q3_K | Q2_K | IQ2_S | Q2_K | IQ1_M | **IQ1_S** |
| blk.0.ffn_down_exps | Q6_K | Q5_K | Q5_K | Q4_K | Q4_K | IQ3_S | Q3_K | Q3_K | Q3_K |
| blk.20.ffn_down_exps | Q5_K | Q5_K | Q4_K | Q4_K | Q3_K | IQ3_S | Q2_K | Q2_K | Q2_K |
| blk.0.attn_gate | Q8_0 | Q8_0 | Q8_0 | Q6_K | Q6_K | Q5_K | Q5_K | Q5_K | Q5_K |
| blk.0.attn_qkv | Q6_K | Q5_K | Q5_K | Q4_K | Q4_K | Q3_K | Q3_K | Q3_K | Q3_K |
| ffn_*_shexp (all) | Q8_0 | Q8_0 | Q8_0 | Q8_0 | Q8_0 | Q8_0 | Q8_0 | Q8_0 | Q8_0 |

Observations:
1. Middle layers 4-35 for gate/up exps slipped to IQ1_S (worse than the IQ1_M of
   T14/T15 non-speed!) - this is the main source of the KLD jump T14->T15.
2. In T13 the error doubled (KLD 0.146 -> 0.296) - there gate/up went to IQ2_S and
   down_exps to IQ3_S: the "IQ2_S for gate/up" step is lossy, in T14 it was compensated
   with Q2_K/IQ1_M.
3. down_exps on middle layers (Q2_K, err 0.266) look "not tight" relative to layers 0-3,
   where Q3_K gives 0.145: another underquantization candidate.
4. attention: attn_qkv/q/k Q3_K (err ~0.16) - underquantized; attn_v and attn_output
   Q4_K/Q5_K (err ~0.04-0.08) - ok; attn_gate Q5_K (err 0.037) - overquantized.
5. shexp (shared experts): Q8_0/Q6_K with error 0.005-0.02 on all tiers from T6 to T15 -
   never dropped by the hierarchy; classic overquantization reserve.
6. output/token_embd Q4_K (err ~0.073 without imatrix) - reasonable, not touched.

## Top "underquantized" (group a)

20 worst by weighted NRMSE (all - IQ1_S gate/up exps, 50 MB each):

| tensor | type | MB | nrmse_w | cos_w |
|---|---|---|---|---|
| `blk.32.ffn_gate_exps.weight` | IQ1_S | 50.0 | 0.5061 | 0.88201 |
| `blk.33.ffn_gate_exps.weight` | IQ1_S | 50.0 | 0.5058 | 0.88232 |
| `blk.34.ffn_gate_exps.weight` | IQ1_S | 50.0 | 0.5018 | 0.88403 |
| `blk.32.ffn_up_exps.weight` | IQ1_S | 50.0 | 0.4983 | 0.88474 |
| `blk.33.ffn_up_exps.weight` | IQ1_S | 50.0 | 0.4980 | 0.88494 |
| `blk.35.ffn_gate_exps.weight` | IQ1_S | 50.0 | 0.4972 | 0.88694 |
| `blk.34.ffn_up_exps.weight` | IQ1_S | 50.0 | 0.4956 | 0.88602 |
| `blk.31.ffn_gate_exps.weight` | IQ1_S | 50.0 | 0.4951 | 0.88683 |
| `blk.29.ffn_gate_exps.weight` | IQ1_S | 50.0 | 0.4936 | 0.88722 |
| `blk.30.ffn_gate_exps.weight` | IQ1_S | 50.0 | 0.4930 | 0.88735 |
| `blk.17.ffn_gate_exps.weight` | IQ1_S | 50.0 | 0.4927 | 0.88790 |
| `blk.19.ffn_gate_exps.weight` | IQ1_S | 50.0 | 0.4925 | 0.88817 |
| `blk.18.ffn_gate_exps.weight` | IQ1_S | 50.0 | 0.4924 | 0.88802 |
| `blk.21.ffn_gate_exps.weight` | IQ1_S | 50.0 | 0.4922 | 0.88832 |
| `blk.22.ffn_gate_exps.weight` | IQ1_S | 50.0 | 0.4921 | 0.88786 |
| `blk.20.ffn_gate_exps.weight` | IQ1_S | 50.0 | 0.4921 | 0.88884 |
| `blk.28.ffn_gate_exps.weight` | IQ1_S | 50.0 | 0.4918 | 0.88810 |
| `blk.5.ffn_gate_exps.weight` | IQ1_S | 50.0 | 0.4917 | 0.88796 |
| `blk.4.ffn_gate_exps.weight` | IQ1_S | 50.0 | 0.4917 | 0.88805 |
| `blk.31.ffn_up_exps.weight` | IQ1_S | 50.0 | 0.4916 | 0.88781 |

Upgrade prices (per tensor 50 MB): IQ1_S->IQ2_S +34 MB, ->Q2_K +34 MB (err 0.49 -> ~0.27
by analogy with layers 0-3), ->Q3_K +60 MB (err -> ~0.13), ->Q4_K +94 MB.
Also underquantized: all 32 ffn_down_exps Q2_K on layers 4-35 (err 0.263-0.268; 68 MB each;
Q2_K->Q3_K +29 MB/tensor), attention q/k/qkv Q3_K (err 0.155-0.184).

## Top "overquantized" (group b)

err < 0.05, sorted by size (all 121 such tensors: 30 attn_gate Q5_K + 91 shexp Q8_0/Q6_K):

| tensor | type | MB | nrmse_w | cos_w |
|---|---|---|---|---|
| `blk.36.attn_gate.weight` | Q5_K | 5.5 | 0.0393 | 0.999227 |
| `blk.8.attn_gate.weight` | Q5_K | 5.5 | 0.0392 | 0.999231 |
| `blk.20.attn_gate.weight` | Q5_K | 5.5 | 0.0391 | 0.999234 |
| `blk.12.attn_gate.weight` | Q5_K | 5.5 | 0.0388 | 0.999246 |
| `blk.32.attn_gate.weight` | Q5_K | 5.5 | 0.0387 | 0.999252 |
| ... (other 25 attn_gate, all 0.036-0.039) | Q5_K | 5.5 | ... | ... |
| ffn_down_shexp x40 | Q8_0 | 1.06 | 0.0055-0.0075 | ~0.99997 |
| ffn_gate_shexp / ffn_up_shexp x32 | Q6_K | 0.82 | 0.019-0.022 | ~0.9998 |
| ffn_gate_shexp / ffn_up_shexp x8 | Q8_0 | 1.06 | 0.0055-0.0075 | ~0.99997 |

The smallest error overall: ffn_*_shexp Q8_0 (0.0055-0.0075) and gate/up_shexp Q6_K
(0.019-0.022). Type degradation reserve for them: Q8_0->Q6_K -0.24 MB/tensor,
Q6_K->Q4_K -0.26 MB/tensor (Q4_K level of error ~0.04-0.08 by analogy with attn_v/output).

## Suggested experiment groups for tensor swap

| group | what | tensors | delta size | expected effect |
|---|---|---|---|---|
| G1 "middle MoE experts -> Q2_K" | gate/up exps IQ1_S -> Q2_K, worst 8 layers (32,33,34, 17-22, 29-31, 35 - 16 tensors) | 16 | **+544 MB** | err 0.49->0.27; should give the largest KLD reduction (main source of T15s degradation) |
| G2 "middle MoE experts -> IQ2_S" | gate/up exps IQ1_S -> IQ2_S, next 8 layers (4,5,11,27,28,29,31,35) | 16 | **+256 MB** | cheaper middle step; check whether IQ2_S pays off (T13 already showed: bad) |
| G3 "attention Q3_K -> Q4_K" | attn_qkv (30) + attn_q/k (20) on all attention layers | 50 | +86 MB | err 0.16->0.08; testing sensitivity of attention to precision |
| G4 "attn_gate Q5_K -> Q4_K" | all 30 attn_gate | 30 | **-30 MB** | err 0.037->~0.08; freeing budget for G1/G2 |
| G5 "shexp Q8_0/Q6_K -> Q6_K/Q4_K" | 121 shexp tensors | 121 | **-30 MB** | err <=0.02-><=0.08; "never dropped by hierarchy" reserve |

Notes:
- G1+G2 cover all 32 middle layers: gate/up exps go to Q2_K/IQ2_S - delta +800 MB,
  net (with G4+G5) ~ +740 MB. This is essentially a "T15.5-speed" between T15-speed
  (KLD 0.505) and T14 (0.399).
- An alternative cheap lever for budget compensation: output.weight or token_embd
  Q4_K -> Q3_K (-61/-64 MB, unweighted err 0.07 -> ~0.12) - only if G1 doesn't fit.
- Only 3% of file size (10.47 GB) sits in the 64 IQ1_S tensors, but they account for
  error x3.4 relative to the Q2_K tensors of the same shape.

## Caveats

- 13 tensors without imatrix (output, token_embd, nextn.eh_proj, blk.40.*); their metrics
  are unweighted. The full list is in the CSV (flag column).
- The imatrix was collected for a different model pass (averaged); importance weights are
  per-channel (per-row), for exps tensors - per-expert (counts shape [1,256]).
- Errors are measured in the quantized domain directly; quality in tokens is only
  confirmed by a KLD run after the swap.
