#pragma once

#include "ggml.h"

#include <cstdint>

// Hadamard fold support for llama-quantize: the block FWHT that gguf_hadamard_fold
// applies to weight rows before quantization, reproduced with the same f64 arithmetic
// so both paths produce identical bytes.
//
// The forward fold computes W_f = W * D * H with identity signs: every row is cut into
// blocks of block_size inputs, each block is transformed by the normalized
// Sylvester-Hadamard H (unnormalized FWHT scaled by 1/sqrt(block_size)).

// fold n_rows rows of ne0 elements from src into dst; both buffers hold raw rows in
// type, which must be GGML_TYPE_BF16, GGML_TYPE_F16 or GGML_TYPE_F32; block_size must
// be a power of two dividing ne0; src and dst must not alias
void llama_hadamard_fold_data(
        const void * src, void * dst, enum ggml_type type,
        int64_t n_rows, int64_t ne0, uint32_t block_size);
