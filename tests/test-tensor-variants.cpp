#include "testing.h"

#include "common.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml.h"
#include "gguf.h"
#include "llama-cpp.h"
#include "llama.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <random>
#include <regex>
#include <set>
#include <string>
#include <vector>

static const uint32_t N_VOCAB = 64;
static const uint32_t N_EMBD  = 256;
static const uint32_t N_FF    = 512;
static const uint32_t N_HEAD  = 2;
static const uint32_t N_LAYER = 2;

static bool verbose = false;

struct tensor_spec {
    std::string name;
    ggml_type type;
    std::vector<int64_t> ne;
};

static void log_callback(ggml_log_level /*level*/, const char * text, void * user_data) {
    if (user_data) { static_cast<std::string *>(user_data)->append(text); }
    if (verbose) { fputs(text, stderr); }
}

static void set_model_kv(struct gguf_context * ctx) {
    gguf_set_val_str(ctx, "general.architecture",                   "llama");
    gguf_set_val_u32(ctx, "llama.vocab_size",                       N_VOCAB);
    gguf_set_val_u32(ctx, "llama.context_length",                   256);
    gguf_set_val_u32(ctx, "llama.embedding_length",                 N_EMBD);
    gguf_set_val_u32(ctx, "llama.feed_forward_length",              N_FF);
    gguf_set_val_u32(ctx, "llama.block_count",                      N_LAYER);
    gguf_set_val_u32(ctx, "llama.attention.head_count",             N_HEAD);
    gguf_set_val_u32(ctx, "llama.attention.head_count_kv",          N_HEAD);
    gguf_set_val_f32(ctx, "llama.attention.layer_norm_rms_epsilon", 1e-5f);
    gguf_set_val_str(ctx, "tokenizer.ggml.model",                   "none");
}

static std::vector<tensor_spec> model_tensors() {
    std::vector<tensor_spec> tensors;
    tensors.push_back({ "token_embd.weight", GGML_TYPE_F32, { N_EMBD, N_VOCAB } });

    for (uint32_t il = 0; il < N_LAYER; il++) {
        const std::string p = "blk." + std::to_string(il) + ".";
        tensors.push_back({ p + "attn_norm.weight",   GGML_TYPE_F32, { N_EMBD } });
        tensors.push_back({ p + "attn_q.weight",      GGML_TYPE_F32, { N_EMBD, N_EMBD } });
        tensors.push_back({ p + "attn_k.weight",      GGML_TYPE_F32, { N_EMBD, N_EMBD } });
        tensors.push_back({ p + "attn_v.weight",      GGML_TYPE_F32, { N_EMBD, N_EMBD } });
        tensors.push_back({ p + "attn_output.weight", GGML_TYPE_F32, { N_EMBD, N_EMBD } });
        tensors.push_back({ p + "ffn_norm.weight",    GGML_TYPE_F32, { N_EMBD } });
        tensors.push_back({ p + "ffn_gate.weight",    GGML_TYPE_F32, { N_EMBD, N_FF } });
        tensors.push_back({ p + "ffn_up.weight",      GGML_TYPE_F32, { N_EMBD, N_FF } });
        tensors.push_back({ p + "ffn_down.weight",    GGML_TYPE_F32, { N_FF, N_EMBD } });
    }

    tensors.push_back({ "output_norm.weight", GGML_TYPE_F32, { N_EMBD } });
    return tensors;
}

// write a GGUF with the model metadata and the given tensors, the data is deterministic per name
static bool write_gguf(const std::string & path, const std::vector<tensor_spec> & tensors, const char * arch = "llama") {
    gguf_context_ptr gguf(gguf_init_empty());
    set_model_kv(gguf.get());
    if (arch != nullptr) {
        gguf_set_val_str(gguf.get(), "general.architecture", arch);
    }

    size_t mem_size = 0;
    for (const auto & spec : tensors) {
        int64_t n_elements = 1;
        for (const int64_t dim : spec.ne) {
            n_elements *= dim;
        }
        const size_t nbytes = n_elements/ggml_blck_size(spec.type)*ggml_type_size(spec.type);
        mem_size += ggml_tensor_overhead() + GGML_PAD(nbytes, 64);
    }

    ggml_init_params params = {
        /*.mem_size   =*/ mem_size,
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ false,
    };
    ggml_context_ptr ctx(ggml_init(params));

    for (const auto & spec : tensors) {
        ggml_tensor * t = ggml_new_tensor(ctx.get(), spec.type, spec.ne.size(), spec.ne.data());
        ggml_set_name(t, spec.name.c_str());

        std::mt19937 gen(std::hash<std::string>{}(spec.name));
        if (spec.type == GGML_TYPE_F32) {
            std::normal_distribution<float> dis(0.0f, 0.1f);
            for (int64_t i = 0; i < ggml_nelements(t); i++) {
                ((float *) t->data)[i] = dis(gen);
            }
        } else {
            // the content only has to be readable, the loader rejects these types before reading it
            for (size_t i = 0; i < ggml_nbytes(t); i++) {
                ((uint8_t *) t->data)[i] = (uint8_t) gen();
            }
        }

        gguf_add_tensor(gguf.get(), t);
    }

    return gguf_write_to_file(gguf.get(), path.c_str(), false);
}

// write a GGUF with the metadata and the tensors of 'base', each tensor taken from the file named in 'sources'
static bool write_mix(
        const std::string & out,
        const std::string & base,
        const std::map<std::string, std::string> & sources = {},
        const std::set<std::string> & skip = {}) {
    struct loaded {
        gguf_context_ptr gguf;
        ggml_context_ptr ctx;
    };

    const auto load = [](const std::string & path) {
        struct ggml_context * ctx = nullptr;
        struct gguf_init_params params = {
            /*.no_alloc = */ false,
            /*.ctx      = */ &ctx,
        };
        loaded res;
        res.gguf.reset(gguf_init_from_file(path.c_str(), params));
        res.ctx.reset(ctx);
        if (!res.gguf) {
            throw std::runtime_error("failed to load " + path);
        }
        return res;
    };

    loaded base_file = load(base);
    std::map<std::string, loaded> others;
    for (const auto & it : sources) {
        if (others.find(it.second) == others.end()) {
            others.emplace(it.second, load(it.second));
        }
    }

    gguf_context_ptr dst(gguf_init_empty());
    gguf_set_kv(dst.get(), base_file.gguf.get());

    // the context of a file loaded with its data also holds the data blob as a tensor, so walk the tensor info
    for (int64_t i = 0; i < gguf_get_n_tensors(base_file.gguf.get()); i++) {
        const std::string name = gguf_get_tensor_name(base_file.gguf.get(), i);
        if (skip.count(name)) {
            continue;
        }
        const auto it = sources.find(name);
        ggml_context * ctx = it == sources.end() ? base_file.ctx.get() : others.at(it->second).ctx.get();
        ggml_tensor * src = ggml_get_tensor(ctx, name.c_str());
        if (src == nullptr) {
            return false;
        }
        gguf_add_tensor(dst.get(), src);
    }

    return gguf_write_to_file(dst.get(), out.c_str(), false);
}

static std::map<std::string, size_t> tensor_sizes(const std::string & path) {
    struct ggml_context * ctx = nullptr;
    struct gguf_init_params params = {
        /*.no_alloc = */ true,
        /*.ctx      = */ &ctx,
    };
    gguf_context_ptr gguf(gguf_init_from_file(path.c_str(), params));
    ggml_context_ptr meta(ctx);

    std::map<std::string, size_t> sizes;
    if (!gguf) {
        return sizes;
    }
    for (int64_t i = 0; i < gguf_get_n_tensors(gguf.get()); i++) {
        sizes[gguf_get_tensor_name(gguf.get(), i)] = gguf_get_tensor_size(gguf.get(), i);
    }
    return sizes;
}

static size_t total_size(const std::map<std::string, size_t> & sizes) {
    size_t total = 0;
    for (const auto & it : sizes) {
        total += it.second;
    }
    return total;
}

static llama_model_ptr load_model(const std::string & path, const char * rules = nullptr,
        llama_load_mode mode = LLAMA_LOAD_MODE_MMAP, bool no_alloc = false) {
    llama_model_params mparams = llama_model_default_params();
    ggml_backend_dev_t devs[] = { nullptr };
    mparams.devices         = devs;
    mparams.load_mode       = mode;
    mparams.no_alloc        = no_alloc;
    mparams.tensor_variants = rules;

    return llama_model_ptr(llama_model_load_from_file(path.c_str(), mparams));
}

static std::vector<float> last_logits(llama_model * model) {
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx   = 16;
    cparams.n_batch = 16;

    llama_context_ptr ctx(llama_init_from_model(model, cparams));
    if (!ctx) {
        throw std::runtime_error("failed to create the context");
    }

    const std::vector<llama_token> tokens = { 1, 2, 3, 4, 5, 6, 7 };
    common_batch batch(ctx.get());
    for (size_t i = 0; i < tokens.size(); i++) {
        batch.add(tokens[i], i, 0, i + 1 == tokens.size());
    }
    if (llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
        throw std::runtime_error("failed to decode");
    }

    const float * logits = llama_get_logits_ith(ctx.get(), tokens.size() - 1);
    return std::vector<float>(logits, logits + N_VOCAB);
}

static void write_rules(const std::string & path, const std::vector<std::string> & lines) {
    std::ofstream f(path);
    f << "# test rules\n";
    for (const auto & line : lines) {
        f << line << "\n";
    }
}

static bool quantize(const std::string & in, const std::string & out, llama_ftype ftype, const char * stats = nullptr) {
    llama_model_quantize_params params = llama_model_quantize_default_params();
    params.ftype = ftype;
    params.pure  = true;
    params.tensor_stats = stats;
    return llama_model_quantize(in.c_str(), out.c_str(), &params) == 0;
}

struct fixture {
    std::string base;
    std::string q4_k;
    std::string q8_0;
};

static int run_tests(testing & t, const std::filesystem::path & dir) {
    fixture f;
    f.base = (dir / "model-f32.gguf").string();
    f.q4_k = (dir / "variants" / "q4_k.gguf").string();
    f.q8_0 = (dir / "variants" / "q8_0.gguf").string();
    std::filesystem::create_directories(dir / "variants");

    if (!write_gguf(f.base, model_tensors())) {
        fprintf(stderr, "failed to create the model\n");
        return 1;
    }
    if (!quantize(f.base, f.q4_k, LLAMA_FTYPE_MOSTLY_Q4_K_M) || !quantize(f.base, f.q8_0, LLAMA_FTYPE_MOSTLY_Q8_0)) {
        fprintf(stderr, "failed to create the variants\n");
        return 1;
    }

    const auto base_sizes = tensor_sizes(f.base);
    const auto q4_k_sizes = tensor_sizes(f.q4_k);
    const auto q8_0_sizes = tensor_sizes(f.q8_0);

    t.test("all tensors from one variant", [&](testing & t) {
        const std::string rules = (dir / "all.txt").string();
        write_rules(rules, { ".* variants/q4_k.gguf" });

        llama_model_ptr ref(load_model(f.q4_k));
        if (!t.assert_true("the variant loads", ref != nullptr)) { return; }
        const std::vector<float> ref_logits = last_logits(ref.get());

        for (const llama_load_mode mode : { LLAMA_LOAD_MODE_MMAP, LLAMA_LOAD_MODE_NONE }) {
            llama_model_ptr model(load_model(f.base, rules.c_str(), mode));
            if (!t.assert_true("the model loads", model != nullptr)) { continue; }
            t.assert_equal("model size", total_size(q4_k_sizes), (size_t) llama_model_size(model.get()));
            t.assert_true("logits", last_logits(model.get()) == ref_logits);
        }

        // the memory-fit pass loads without allocation and without mmap
        llama_model_ptr model(load_model(f.base, rules.c_str(), LLAMA_LOAD_MODE_NONE, /*no_alloc =*/ true));
        if (t.assert_true("the model loads without allocation", model != nullptr)) {
            t.assert_equal("model size", total_size(q4_k_sizes), (size_t) llama_model_size(model.get()));
        }
    });

    t.test("mix equals the same mix in one file", [&](testing & t) {
        // an exact name, then a regex, then another exact name; the rest stays in the model
        const std::vector<std::pair<std::string, std::string>> rules = {
            { "blk\\.0\\.attn_q\\.weight",  "variants/q8_0.gguf" },
            { "blk\\.0\\..*",               "variants/q4_k.gguf" },
            { "blk\\.1\\.ffn_down\\.weight", "variants/q8_0.gguf" },
        };

        std::map<std::string, std::string> sources;
        size_t expected = 0;
        for (const auto & it : base_sizes) {
            std::string file = f.base;
            for (const auto & rule : rules) {
                if (std::regex_match(it.first, std::regex(rule.first))) {
                    file = (dir / rule.second).string();
                    break;
                }
            }
            sources[it.first] = file;
            expected += tensor_sizes(file).at(it.first);
        }

        const std::string mixed = (dir / "mixed.gguf").string();
        if (!t.assert_true("the mixed file is written", write_mix(mixed, f.base, sources))) { return; }

        llama_model_ptr ref(load_model(mixed));
        if (!t.assert_true("the mixed file loads", ref != nullptr)) { return; }
        const std::vector<float> ref_logits = last_logits(ref.get());

        const std::string rules_path = (dir / "mix.txt").string();
        write_rules(rules_path, { "blk.0.attn_q.weight variants/q8_0.gguf", "blk\\.0\\..* variants/q4_k.gguf", "blk.1.ffn_down.weight variants/q8_0.gguf" });

        for (const llama_load_mode mode : { LLAMA_LOAD_MODE_MMAP, LLAMA_LOAD_MODE_NONE }) {
            llama_model_ptr model(load_model(f.base, rules_path.c_str(), mode));
            if (!t.assert_true("the model loads", model != nullptr)) { continue; }
            t.assert_equal("model size", expected, (size_t) llama_model_size(model.get()));
            t.assert_true("logits", last_logits(model.get()) == ref_logits);
        }

        // the mix is neither the model nor a pure variant
        llama_model_ptr base(load_model(f.base));
        llama_model_ptr q4_k(load_model(f.q4_k));
        t.assert_true("the mix differs from the model", last_logits(base.get()) != ref_logits);
        t.assert_true("the mix differs from the variant", last_logits(q4_k.get()) != ref_logits);
    });

    t.test("first matching rule wins", [&](testing & t) {
        const std::string rules = (dir / "first.txt").string();
        write_rules(rules, { ".* variants/q4_k.gguf", "blk\\.0\\.attn_q\\.weight variants/q8_0.gguf" });

        llama_model_ptr ref(load_model(f.q4_k));
        llama_model_ptr model(load_model(f.base, rules.c_str()));
        if (!t.assert_true("the model loads", model != nullptr)) { return; }
        t.assert_equal("model size", total_size(q4_k_sizes), (size_t) llama_model_size(model.get()));
        t.assert_true("logits", last_logits(model.get()) == last_logits(ref.get()));
    });

    t.test("rules on the model file", [&](testing & t) {
        const std::string rules = (dir / "self.txt").string();
        write_rules(rules, { ".* " + f.base });

        llama_model_ptr ref(load_model(f.base));
        llama_model_ptr model(load_model(f.base, rules.c_str()));
        if (!t.assert_true("the model loads", model != nullptr)) { return; }
        t.assert_equal("model size", total_size(base_sizes), (size_t) llama_model_size(model.get()));
        t.assert_true("logits", last_logits(model.get()) == last_logits(ref.get()));
    });

    t.test("pattern without a match", [&](testing & t) {
        const std::string rules = (dir / "nomatch.txt").string();
        write_rules(rules, { "blk\\.9\\..* variants/q4_k.gguf" });

        llama_model_ptr model(load_model(f.base, rules.c_str()));
        if (!t.assert_true("the model loads", model != nullptr)) { return; }
        t.assert_equal("model size", total_size(base_sizes), (size_t) llama_model_size(model.get()));
    });

    t.test("tensor stats", [&](testing & t) {
        const std::string stats = (dir / "stats.jsonl").string();
        if (!t.assert_true("quantization succeeds", quantize(f.base, (dir / "stats.gguf").string(), LLAMA_FTYPE_MOSTLY_Q8_0, stats.c_str()))) { return; }

        std::ifstream in(stats);
        size_t n_lines = 0;
        size_t n_quantized = 0;
        bool ok = true;
        std::string line;
        while (std::getline(in, line)) {
            n_lines++;
            const auto value = [&](const char * key) {
                const size_t pos = line.find(key);
                return pos == std::string::npos ? NAN : std::strtod(line.c_str() + pos + strlen(key), nullptr);
            };
            if (line.front() != '{' || line.back() != '}' || line.find("\"name\": \"") == std::string::npos) {
                ok = false;
            }
            const double nmse = value("\"nmse\": ");
            const double cos  = value("\"cos\": ");
            if (!(nmse >= 0.0) || !(cos <= 1.0001)) {
                ok = false;
            }
            if (line.find("\"quantized\": true") != std::string::npos) {
                n_quantized++;
                if (!(nmse > 0.0 && nmse < 0.1)) {
                    ok = false;
                }
            } else if (nmse != 0.0) {
                ok = false;
            }
        }
        t.assert_true("every line is a tensor record", ok);
        t.assert_equal("one line per tensor", base_sizes.size(), n_lines);
        t.assert_equal("quantized tensors", base_sizes.size() - (1 + N_LAYER*2), n_quantized);
    });

    t.test("scale tensors follow the weight", [&](testing & t) {
        std::vector<tensor_spec> tensors = model_tensors();
        tensors.push_back({ "blk.0.attn_q.scale", GGML_TYPE_F32, { 1 } });

        const std::string base = (dir / "scale-base.gguf").string();
        const std::string with = (dir / "scale-with.gguf").string();
        const std::string without = (dir / "scale-without.gguf").string();
        if (!t.assert_true("the model is written", write_gguf(base, tensors))) { return; }
        if (!t.assert_true("the variant is quantized", quantize(base, with, LLAMA_FTYPE_MOSTLY_Q4_K_M))) { return; }
        if (!t.assert_true("the variant without the scale is written", write_mix(without, base, {}, { "blk.0.attn_q.scale" }))) { return; }

        const std::string rules_with = (dir / "scale-with.txt").string();
        const std::string rules_without = (dir / "scale-without.txt").string();
        write_rules(rules_with, { "blk\\.0\\.attn_q\\.weight " + with });
        write_rules(rules_without, { "blk\\.0\\.attn_q\\.weight " + without });

        // the rule moves one tensor, so the size is the model size with that tensor and its scale replaced
        const std::string weight = "blk.0.attn_q.weight";
        const std::string scale  = "blk.0.attn_q.scale";
        const auto with_sizes    = tensor_sizes(with);
        const auto without_sizes = tensor_sizes(without);

        llama_model_ptr model(load_model(base, rules_with.c_str()));
        if (t.assert_true("the model loads with the scale of the variant", model != nullptr)) {
            const size_t expected = total_size(base_sizes) + with_sizes.at(scale) - base_sizes.at(weight) + with_sizes.at(weight);
            t.assert_equal("model size", expected, (size_t) llama_model_size(model.get()));
        }

        model.reset(load_model(base, rules_without.c_str()).release());
        if (t.assert_true("the model loads without the scale", model != nullptr)) {
            const size_t expected = total_size(base_sizes) - base_sizes.at(weight) + without_sizes.at(weight);
            t.assert_equal("the scale of the model is dropped", expected, (size_t) llama_model_size(model.get()));
        }
    });

    t.test("rejected variant files", [&](testing & t) {
        const auto rejected = [&](const std::string & name, const std::vector<tensor_spec> & tensors, const char * arch, const std::string & rule) {
            const std::string path = (dir / (name + ".gguf")).string();
            const std::string rules = (dir / (name + ".txt")).string();
            write_rules(rules, { rule });
            if (!t.assert_true(name + ": the file is written", write_gguf(path, tensors, arch))) { return; }
            t.assert_true(name + ": the load fails", load_model(f.base, rules.c_str()) == nullptr);
        };

        std::vector<tensor_spec> one = model_tensors();
        one.resize(1); // token_embd.weight only
        one[0].name = "output_norm.weight";

        std::vector<tensor_spec> shape = model_tensors();
        shape[2].ne = { N_EMBD, N_EMBD*2 };

        std::vector<tensor_spec> prism = model_tensors();
        prism[2].type = GGML_TYPE_PQ2_0;

        // a type that takes a weight scale needs the scale in the model file and in the variant file
        std::vector<tensor_spec> scaled = model_tensors();
        scaled[2].type = GGML_TYPE_F8_E4M3;

        std::vector<tensor_spec> scaled_with = scaled;
        scaled_with.push_back({ "blk.0.attn_q.scale", GGML_TYPE_F32, { 1 } });

        rejected("missing", one,   "llama", "token_embd\\.weight " + (dir / "missing.gguf").string());
        rejected("shape",   shape, "llama", "blk\\.0\\.attn_q\\.weight " + (dir / "shape.gguf").string());
        rejected("prism",   prism, "llama", "blk\\.0\\.attn_q\\.weight " + (dir / "prism.gguf").string());
        rejected("arch",    model_tensors(), "qwen3", "token_embd\\.weight " + (dir / "arch.gguf").string());
        rejected("no-scale",     scaled,      "llama", "blk\\.0\\.attn_q\\.weight " + (dir / "no-scale.gguf").string());
        rejected("scale-in-file", scaled_with, "llama", "blk\\.0\\.attn_q\\.weight " + (dir / "scale-in-file.gguf").string());

        const std::string rules = (dir / "empty.txt").string();
        write_rules(rules, {});
        t.assert_true("no rules: the load fails", load_model(f.base, rules.c_str()) == nullptr);

        const std::string no_rules_file = (dir / "does-not-exist.txt").string();
        t.assert_true("no rules file: the load fails", load_model(f.base, no_rules_file.c_str()) == nullptr);
    });

    return t.summary();
}

int main(int argc, char ** argv) {
    testing t;

    const char * env = getenv("LLAMA_TEST_VERBOSE");
    verbose = env && std::string(env) == "1";
    t.verbose = verbose;
    llama_log_set(log_callback, nullptr);

    if (argc > 1) { t.set_filter(argv[1]); }

    llama_backend_init();
    const std::filesystem::path dir = std::filesystem::temp_directory_path() / ("test-tensor-variants-" + std::to_string(std::random_device{}()));
    std::filesystem::create_directories(dir);
    const int ret = run_tests(t, dir);
    std::filesystem::remove_all(dir);
    llama_backend_free();

    return ret;
}
