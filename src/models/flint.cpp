#include "models.h"

#include <map>
#include <vector>

void llama_model_flint::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_LEADING_DENSE_BLOCK_COUNT,   hparams.n_layer_dense_lead);
    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all);
    ml.get_key(LLM_KV_EXPERT_SHARED_COUNT,         hparams.n_expert_shared);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_SCALE,        hparams.expert_weights_scale, false);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_NORM,         hparams.expert_weights_norm);
    ml.get_key(LLM_KV_EXPERT_GATING_FUNC,          hparams.expert_gating_func);

    ml.get_key(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, hparams.n_ff_shexp);
    ml.get_arr(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, hparams.is_swa_impl);
    ml.get_arr(LLM_KV_ATTENTION_ROPE_PATTERN, hparams.rope_pattern);
    ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW, hparams.n_swa);
    hparams.swa_type = LLAMA_SWA_TYPE_STANDARD;
    type = LLM_TYPE_UNKNOWN;
}

void llama_model_flint::load_arch_tensors(llama_model_loader & ml) {
    LLAMA_LOAD_LOCALS;

    const int64_t n_ff_exp        = hparams.n_ff_exp();

    // merge separate weight pairs into one matmul weight at load (row concat, GGUF untouched):
    // q/k/v -> one [n_embd, n_embd_qkv] matvec, shexp gate/up -> one [n_embd, 2*n_ff_shexp] matvec
    const char * merge_env = getenv("LLAMA_MERGE_WEIGHTS");
    const bool can_merge = (!merge_env || strcmp(merge_env, "0") != 0) && !ml.no_alloc && !ml.files.empty();

    // meta of a GGUF tensor, nullptr if absent
    auto weight_meta = [&](enum llm_tensor t, int bid) -> const ggml_tensor * {
        const auto * w = ml.get_weight(tn(t, "weight", bid).str().c_str());
        return w ? w->tensor : nullptr;
    };

    // all parts of a merge must exist with one type and the same row width
    auto mergeable = [&](std::initializer_list<std::pair<enum llm_tensor, int64_t>> parts, int bid) -> bool {
        ggml_type type = GGML_TYPE_COUNT;
        for (const auto & [t, n_rows] : parts) {
            const ggml_tensor * meta = weight_meta(t, bid);
            if (!meta || meta->ne[1] != n_rows) {
                return false;
            }
            if (type == GGML_TYPE_COUNT) {
                type = meta->type;
            } else if (meta->type != type) {
                return false;
            }
        }
        return true;
    };

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, 0);

    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), {n_embd}, 0);
    output      = create_tensor(tn(LLM_TENSOR_OUTPUT,      "weight"), {n_embd, n_vocab}, 0);

    for (int i = 0; i < n_layer; ++i) {
        auto & layer = layers[i];

        layer.attn_norm = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "weight", i), {n_embd}, 0);

        const int64_t n_embd_q = n_embd_head_k * n_head;

        if (can_merge && mergeable({{LLM_TENSOR_ATTN_Q, n_embd_q}, {LLM_TENSOR_ATTN_K, n_embd_k_gqa}, {LLM_TENSOR_ATTN_V, n_embd_v_gqa}}, i)) {
            // the separate tensors are skipped and merged into one attn_qkv weight after load
            create_tensor_qkv(layer, i, n_embd, n_embd_q, n_embd_k_gqa, n_embd_v_gqa, TENSOR_SKIP);
            qkv_merge_layers.push_back(i);
        } else if (!ml.files.empty()) {
            create_tensor_qkv(layer, i, n_embd, n_embd_q, n_embd_k_gqa, n_embd_v_gqa, 0);
        } else {
            // dummy models get a virtual merged tensor so that the graph is bit-exact across save/load
            layer.wqkv = create_tensor(tn(LLM_TENSOR_ATTN_QKV, "weight", i), {n_embd, n_embd_q + n_embd_k_gqa + n_embd_v_gqa}, TENSOR_NOT_REQUIRED);
            layer.wqkv_b = create_tensor(tn(LLM_TENSOR_ATTN_QKV, "bias", i), {n_embd_q + n_embd_k_gqa + n_embd_v_gqa}, TENSOR_NOT_REQUIRED | TENSOR_SKIP_IF_VIRTUAL);
            if (!layer.wqkv_b) {
                layer.wq_b = create_tensor(tn(LLM_TENSOR_ATTN_Q, "bias", i), {n_embd_q}, TENSOR_NOT_REQUIRED);
                layer.wk_b = create_tensor(tn(LLM_TENSOR_ATTN_K, "bias", i), {n_embd_k_gqa}, TENSOR_NOT_REQUIRED);
                layer.wv_b = create_tensor(tn(LLM_TENSOR_ATTN_V, "bias", i), {n_embd_v_gqa}, TENSOR_NOT_REQUIRED);
            }
        }
        layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i), {n_embd_head_k * n_head, n_embd}, 0);

        layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", i), {n_embd_head_k}, 0);
        layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", i), {n_embd_head_k}, 0);

        layer.attn_sinks = create_tensor(tn(LLM_TENSOR_ATTN_SINKS, "weight", i), {n_head}, 0);

        layer.ffn_norm = create_tensor(tn(LLM_TENSOR_FFN_NORM, "weight", i), {n_embd}, 0);

        if (i < (int) hparams.n_layer_dense_lead) {
            layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", i), {n_embd,   n_ff}, 0);
            layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), {  n_ff, n_embd}, 0);
            layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), {n_embd,   n_ff}, 0);
        } else {
            layer.ffn_gate_inp = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP, "weight", i), {n_embd, n_expert}, 0);
            layer.ffn_exp_probs_b = create_tensor(tn(LLM_TENSOR_FFN_EXP_PROBS_B, "bias", i), {n_expert}, TENSOR_NOT_REQUIRED);

            if (n_expert == 0) {
                throw std::runtime_error("n_expert must be > 0");
            }
            if (n_expert_used == 0) {
                throw std::runtime_error("n_expert_used must be > 0");
            }

            // MoE branch
            layer.ffn_gate_exps = create_tensor(tn(LLM_TENSOR_FFN_GATE_EXPS, "weight", i), {  n_embd, n_ff_exp, n_expert}, 0);
            layer.ffn_down_exps = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", i), {n_ff_exp,   n_embd, n_expert}, 0);
            layer.ffn_up_exps   = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,   "weight", i), {  n_embd, n_ff_exp, n_expert}, 0);

            // Shared expert branch
            const int64_t n_ff_shexp = hparams.n_ff_shexp;

            // dummy models get a virtual merged tensor so that the merged path is bit-exact across save/load
            layer.ffn_gate_up_shexp = create_tensor(tn(LLM_TENSOR_FFN_GATE_UP_SHEXP, "weight", i), {n_embd, 2*n_ff_shexp}, TENSOR_NOT_REQUIRED);
            if (layer.ffn_gate_up_shexp) {
                layer.ffn_down_shexp = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP, "weight", i), {n_ff_shexp, n_embd}, 0);
            } else if (can_merge && mergeable({{LLM_TENSOR_FFN_GATE_SHEXP, n_ff_shexp}, {LLM_TENSOR_FFN_UP_SHEXP, n_ff_shexp}}, i)) {
                // the gate/up tensors are skipped and merged into one gate_up weight after load
                create_tensor(tn(LLM_TENSOR_FFN_GATE_SHEXP, "weight", i), {n_embd, n_ff_shexp}, TENSOR_SKIP);
                create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,   "weight", i), {n_embd, n_ff_shexp}, TENSOR_SKIP);
                layer.ffn_down_shexp = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP, "weight", i), {n_ff_shexp, n_embd}, 0);
                shexp_merge_layers.push_back(i);
            } else {
                layer.ffn_gate_shexp = create_tensor(tn(LLM_TENSOR_FFN_GATE_SHEXP, "weight", i), {n_embd, n_ff_shexp}, 0);
                layer.ffn_down_shexp = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP, "weight", i), {n_ff_shexp, n_embd}, 0);
                layer.ffn_up_shexp   = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,   "weight", i), {n_embd, n_ff_shexp}, 0);
            }
        }
    }
}

llama_rope_params llama_model_flint::get_rope_params(const llama_cparams & cparams, int il) const {
    auto res = llama_model::get_rope_params(cparams, il);

    // the SWA layers use the global base and scale
    res.freq_base  = cparams.rope_freq_base;
    res.freq_scale = cparams.rope_freq_scale;

    return res;
}

std::unique_ptr<llm_graph_context> llama_model_flint::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(params);
}

llama_model_flint::graph::graph(const llm_graph_params & params) :
    llm_graph_context(params) {
    const int64_t n_embd_head = hparams.n_embd_head_v();

    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());
    GGML_ASSERT(n_embd_head == n_rot);

    ggml_tensor * cur;
    ggml_tensor * inpL;

    inpL = build_inp_embd(model.tok_embd);

    // inp_pos - contains the positions
    ggml_tensor * inp_pos = build_inp_pos();

    auto * inp_attn = build_attn_inp_kv_iswa();

    ggml_tensor * inp_out_ids = build_inp_out_ids();

    for (int il = 0; il < n_layer; ++il) {
        res->t_layer_inp[il] = inpL;
        ggml_tensor * inpSA = inpL;

        // norm
        cur = build_norm(inpL, model.layers[il].attn_norm, NULL, LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        // self_attention
        {
            // compute Q and K and RoPE them
            auto [Qcur, Kcur, Vcur] = build_qkv(model.layers[il], cur,
                    n_embd_head, n_head, n_head_kv, il);

            Qcur = build_norm(Qcur, model.layers[il].attn_q_norm, nullptr, LLM_NORM_RMS, il);
            Kcur = build_norm(Kcur, model.layers[il].attn_k_norm, nullptr, LLM_NORM_RMS, il);
            Qcur = build_rope(Qcur, inp_pos, il);
            Kcur = build_rope(Kcur, inp_pos, il);
            cb(Qcur, "Qcur", il);
            cb(Kcur, "Kcur", il);
            cb(Vcur, "Vcur", il);

            cur = build_attn(inp_attn,
                    model.layers[il].wo, model.layers[il].wo_b,
                    Qcur, Kcur, Vcur, nullptr, model.layers[il].attn_sinks, nullptr, 1.0f / sqrtf(float(n_embd_head)), il);
        }
        if (il == n_layer - 1 && inp_out_ids) {
            cur   = ggml_get_rows(ctx0, cur, inp_out_ids);
            inpSA = ggml_get_rows(ctx0, inpSA, inp_out_ids);
        }
        ggml_tensor * ffn_inp = ggml_add(ctx0, cur, inpSA);
        cb(ffn_inp, "ffn_inp", il);

        // MoE branch
        cur = build_norm(ffn_inp, model.layers[il].ffn_norm, NULL, LLM_NORM_RMS, il);
        cb(cur, "ffn_norm", il);

        if ((uint32_t) il < hparams.n_layer_dense_lead) {
            cur = build_ffn(cur,
                    model.layers[il].ffn_up, NULL,
                    model.layers[il].ffn_gate, NULL,
                    model.layers[il].ffn_down, NULL,
                    NULL, LLM_FFN_SILU, LLM_FFN_PAR, il);
            cb(cur, "ffn_out", il);
        } else {
            ggml_tensor * moe_out = build_moe_ffn(cur,
                model.layers[il].ffn_gate_inp,
                model.layers[il].ffn_up_exps,
                model.layers[il].ffn_gate_exps,
                model.layers[il].ffn_down_exps,
                model.layers[il].ffn_exp_probs_b,
                n_expert, n_expert_used,
                LLM_FFN_SILU, hparams.expert_weights_norm,
                hparams.expert_weights_scale,
                (llama_expert_gating_func_type) hparams.expert_gating_func,
                il);
            cb(moe_out, "ffn_moe_out", il);

            {
                ggml_tensor * ffn_shexp;
                if (model.layers[il].ffn_gate_up_shexp) {
                    ffn_shexp = build_ffn_gate_up(cur,
                        model.layers[il].ffn_gate_up_shexp,
                        model.layers[il].ffn_down_shexp,
                        nullptr, il);
                } else {
                    ffn_shexp = build_ffn(cur,
                        model.layers[il].ffn_up_shexp, NULL,
                        model.layers[il].ffn_gate_shexp, NULL,
                        model.layers[il].ffn_down_shexp, NULL,
                        NULL, LLM_FFN_SILU, LLM_FFN_PAR, il);
                }
                cb(ffn_shexp, "ffn_shexp", il);

                cur = ggml_add(ctx0, moe_out, ffn_shexp);
                cb(cur, "ffn_out", il);
            }
        }
        cur = ggml_add(ctx0, cur, ffn_inp);

        cur = build_cvec(cur, il);
        cb(cur, "l_out", il);

        // input for next layer
        inpL = cur;
    }
    cur = inpL;

    cur = build_norm(cur, model.output_norm, NULL, LLM_NORM_RMS, -1);

    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    // lm_head
    cur = build_lora_mm(model.output, cur);

    cb(cur, "result_output", -1);
    res->t_logits = cur;
}

// merge the skipped weight parts into single matmul weights (byte concat of rows: quantized
// rows are self-contained, so the merged weight is identical to loading a fused GGUF tensor)
void llama_model_flint::load_tensors_post(llama_model_loader & ml) {
    if (qkv_merge_layers.empty() && shexp_merge_layers.empty()) {
        return;
    }

    struct merge_task {
        ggml_tensor * dst = nullptr;
        ggml_tensor ** slot = nullptr;
        // part weight, destination byte offset
        std::vector<std::pair<const llama_model_loader::llama_tensor_weight *, size_t>> parts;
    };

    std::vector<merge_task> tasks;
    std::map<ggml_backend_buffer_type_t, ggml_context *> ctx_by_buft;

    auto queue_merge = [&](ggml_tensor ** slot, const char * name,
            std::initializer_list<std::pair<const char *, int64_t>> parts,
            const char * anchor_name) {
        ggml_type type = GGML_TYPE_COUNT;
        int64_t n_rows = 0;
        merge_task task;
        task.slot = slot;

        for (const auto & [pname, part_rows] : parts) {
            const auto * w = ml.get_weight(pname);
            GGML_ASSERT(w);
            if (type == GGML_TYPE_COUNT) {
                type = w->tensor->type;
            }
            task.parts.push_back({w, n_rows*ggml_row_size(type, w->tensor->ne[0])});
            n_rows += part_rows;
        }

        // one context per buffer type -> one buffer per buffer type;
        // place the merged weight with the other matmul weights of its layer
        const auto buft_it = ml.matmul_weight_bufts.find(anchor_name);
        GGML_ASSERT(buft_it != ml.matmul_weight_bufts.end());
        ggml_backend_buffer_type_t buft = buft_it->second;
        auto it = ctx_by_buft.find(buft);
        if (it == ctx_by_buft.end()) {
            ggml_init_params params = {
                /*.mem_size   =*/ ggml_tensor_overhead()*(qkv_merge_layers.size() + shexp_merge_layers.size()),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };
            ggml_context * ctx = ggml_init(params);
            GGML_ASSERT(ctx);
            it = ctx_by_buft.emplace(buft, ctx).first;
            merge_ctxs.emplace_back(ctx);
        }

        // the merged tensor is 2D: [row width, total rows]
        ggml_tensor * dst = ggml_new_tensor_2d(it->second, type, task.parts.front().first->tensor->ne[0], n_rows);
        ggml_set_name(dst, name);
        task.dst = dst;
        *slot = dst;
        tasks.push_back(std::move(task));
    };

    for (int il : qkv_merge_layers) {
        queue_merge(&layers[il].wqkv, tn(LLM_TENSOR_ATTN_QKV, "weight", il).str().c_str(), {
            {tn(LLM_TENSOR_ATTN_Q, "weight", il).str().c_str(), hparams.n_embd_head_k(il)*hparams.n_head(il)},
            {tn(LLM_TENSOR_ATTN_K, "weight", il).str().c_str(), hparams.n_embd_k_gqa(il)},
            {tn(LLM_TENSOR_ATTN_V, "weight", il).str().c_str(), hparams.n_embd_v_gqa(il)},
        }, tn(LLM_TENSOR_ATTN_OUT, "weight", il).str().c_str());
    }

    for (int il : shexp_merge_layers) {
        queue_merge(&layers[il].ffn_gate_up_shexp, tn(LLM_TENSOR_FFN_GATE_UP_SHEXP, "weight", il).str().c_str(), {
            {tn(LLM_TENSOR_FFN_GATE_SHEXP, "weight", il).str().c_str(), hparams.n_ff_shexp},
            {tn(LLM_TENSOR_FFN_UP_SHEXP,   "weight", il).str().c_str(), hparams.n_ff_shexp},
        }, tn(LLM_TENSOR_FFN_DOWN_SHEXP, "weight", il).str().c_str());
    }

    // allocate the merged weights next to the other matmul weights of their device
    for (const auto & [buft, ctx] : ctx_by_buft) {
        ggml_backend_buffer_ptr buf { ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft) };
        if (!buf) {
            throw std::runtime_error("failed to allocate merged weight buffer");
        }
        ggml_backend_buffer_set_usage(buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        merge_bufs.push_back(std::move(buf));
    }

    // copy the part data into the merged weights
    std::vector<uint8_t> staging;
    for (const auto & task : tasks) {
        for (const auto & [w, offs] : task.parts) {
            const size_t nbytes = ggml_nbytes(w->tensor);
            staging.resize(nbytes);
            const void * data = ml.load_data_range(*w, 0, nbytes, staging.data());
            ggml_backend_tensor_set(task.dst, data, offs, nbytes);
        }
        LLAMA_LOG_INFO("%s: merged %s (%zu parts)\n", __func__, ggml_get_name(task.dst), task.parts.size());
    }
}
