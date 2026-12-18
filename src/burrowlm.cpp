// BurrowLM core: model loading with automatic RAM/VRAM placement,
// generation, chat sessions and task helpers, on top of llama.cpp.

#include "internal.hpp"

#include <gguf.h>
#include <llama.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <thread>

#if defined(_WIN32)
#  include <windows.h>
#  include <fcntl.h>
#  include <io.h>
#endif
#if defined(__ANDROID__)
#  include <android/log.h>
#endif

#ifndef BRW_VERSION_STRING
#  define BRW_VERSION_STRING "0.1.0"
#endif

// ============================================================================
// errors
// ============================================================================

namespace burrowlm {

static thread_local std::string g_last_error;

void set_error(const std::string & msg) { g_last_error = msg; }
void clear_error() { g_last_error.clear(); }
brw_status fail(brw_status code, const std::string & msg) { set_error(msg); return code; }

char * dup_string(const std::string & s) {
    char * p = static_cast<char *>(malloc(s.size() + 1));
    if (p) memcpy(p, s.c_str(), s.size() + 1);
    return p;
}

} // namespace burrowlm

using namespace burrowlm;

// ============================================================================
// internal types
// ============================================================================

namespace {

struct CancelFlags {
    std::atomic<bool> * a = nullptr;
    std::atomic<bool> * b = nullptr;
    bool cancelled() const { return (a && a->load()) || (b && b->load()); }
};

bool abort_cb(void * data) { return static_cast<CancelFlags *>(data)->cancelled(); }

struct CtxDeleter   { void operator()(llama_context * c) const { if (c) llama_free(c); } };
struct BatchDeleter { void operator()(llama_batch_ext * b) const { if (b) llama_batch_ext_free(b); } };
struct SmplDeleter  { void operator()(llama_sampler * s) const { if (s) llama_sampler_free(s); } };
using CtxPtr   = std::unique_ptr<llama_context, CtxDeleter>;
using BatchPtr = std::unique_ptr<llama_batch_ext, BatchDeleter>;
using SmplPtr  = std::unique_ptr<llama_sampler, SmplDeleter>;

struct GgufMeta {
    std::string arch, name;
    int64_t n_layer = 0, n_embd = 0, n_head = 0, n_head_kv = 0, n_ctx_train = 0;
    bool    has_pooling = false;
};

} // namespace

struct brw_model {
    llama_model *       model = nullptr;
    const llama_vocab * vocab = nullptr;
    GgufMeta            meta;
    int32_t             n_ctx = 0;
    int32_t             n_threads = 4;
    int32_t             n_gpu_layers = 0;
    std::string         chat_template; // empty -> use "chatml"
    bool                has_template = false;

    std::mutex          mtx;           // guards task_ctx / embd_ctx
    CtxPtr              task_ctx;
    CtxPtr              embd_ctx;
    CancelFlags         task_cancel_flags;
    std::atomic<bool>   cancel{false};

    ~brw_model() {
        task_ctx.reset();
        embd_ctx.reset();
        if (model) llama_model_free(model);
    }
};

struct brw_session {
    brw_model *       m = nullptr;
    CtxPtr            ctx;
    CancelFlags       flags;
    std::atomic<bool> cancel{false};
    std::string       system_prompt;
    std::vector<std::pair<std::string, std::string>> messages; // role, content
    std::string       fed;        // formatted text currently held in the KV cache
    int32_t           n_past = 0;
};

// ============================================================================
// library
// ============================================================================

namespace {

std::once_flag    g_init_once;
std::atomic<int>  g_log_level{0};
std::atomic<int>  g_last_log_level{GGML_LOG_LEVEL_NONE};

void log_cb(enum ggml_log_level level, const char * text, void *) {
    int lvl = level == GGML_LOG_LEVEL_CONT ? g_last_log_level.load() : int(level);
    g_last_log_level = lvl;
    const int want = g_log_level.load();
    if (want <= 0) return;
    const int min_level = want == 1 ? GGML_LOG_LEVEL_ERROR : want == 2 ? GGML_LOG_LEVEL_WARN : GGML_LOG_LEVEL_INFO;
    if (lvl < min_level) return;
#if defined(__ANDROID__)
    __android_log_print(lvl >= GGML_LOG_LEVEL_ERROR ? ANDROID_LOG_ERROR : ANDROID_LOG_INFO, "burrowlm", "%s", text);
#else
    fputs(text, stderr);
#endif
}

void ensure_init() {
    std::call_once(g_init_once, [] {
        llama_log_set(log_cb, nullptr);
        ggml_backend_load_all();
        llama_backend_init();
    });
}

int32_t default_threads() {
    unsigned hc = std::thread::hardware_concurrency();
    if (hc == 0) return 4;
    // Phones have big.LITTLE cores; using only the faster half is usually quicker.
    if (hc <= 4) return int32_t(hc);
    return int32_t(std::min(8u, std::max(4u, hc / 2)));
}

} // namespace

extern "C" {

const char * brw_version(void) { return BRW_VERSION_STRING; }
void brw_init(void) { ensure_init(); }
void brw_shutdown(void) { llama_backend_free(); }
const char * brw_last_error(void) { return g_last_error.c_str(); }
void brw_string_free(char * s) { free(s); }
void brw_set_log_level(int32_t level) { g_log_level = level; }
void brw_secure_zero(void * ptr, size_t size) { secure_zero(ptr, size); }

brw_status brw_get_device_info(brw_device_info * out) {
    if (!out) return fail(BRW_ERR_INVALID_ARG, "out is NULL");
    ensure_init();
    query_device(*out);
    return BRW_OK;
}

brw_model_params brw_model_default_params(void) {
    brw_model_params p;
    p.device              = BRW_DEVICE_AUTO;
    p.n_gpu_layers        = BRW_GPU_LAYERS_AUTO;
    p.n_ctx               = 0;
    p.n_threads           = 0;
    p.memory_budget_bytes = 0;
    p.use_mmap            = true;
    return p;
}

brw_gen_params brw_gen_default_params(void) {
    brw_gen_params p;
    p.max_tokens     = 512;
    p.temperature    = 0.7f;
    p.top_p          = 0.95f;
    p.top_k          = 40;
    p.min_p          = 0.05f;
    p.repeat_penalty = 1.1f;
    p.seed           = 0;
    p.grammar        = nullptr;
    return p;
}

} // extern "C"

// ============================================================================
// model loading
// ============================================================================

namespace {

int64_t gguf_int(const gguf_context * g, const std::string & key) {
    const int64_t id = gguf_find_key(g, key.c_str());
    if (id < 0) return 0;
    switch (gguf_get_kv_type(g, id)) {
        case GGUF_TYPE_UINT32: return gguf_get_val_u32(g, id);
        case GGUF_TYPE_INT32:  return gguf_get_val_i32(g, id);
        case GGUF_TYPE_UINT64: return int64_t(gguf_get_val_u64(g, id));
        default:               return 0; // per-layer arrays etc.: unknown
    }
}

std::string gguf_str(const gguf_context * g, const char * key) {
    const int64_t id = gguf_find_key(g, key);
    if (id < 0 || gguf_get_kv_type(g, id) != GGUF_TYPE_STRING) return {};
    return gguf_get_val_str(g, id);
}

bool read_meta(gguf_context * g, GgufMeta & m) {
    if (!g) return false;
    m.arch = gguf_str(g, "general.architecture");
    m.name = gguf_str(g, "general.name");
    const std::string a = m.arch;
    m.n_layer     = gguf_int(g, a + ".block_count");
    m.n_embd      = gguf_int(g, a + ".embedding_length");
    m.n_head      = gguf_int(g, a + ".attention.head_count");
    m.n_head_kv   = gguf_int(g, a + ".attention.head_count_kv");
    m.n_ctx_train = gguf_int(g, a + ".context_length");
    m.has_pooling = gguf_find_key(g, (a + ".pooling_type").c_str()) >= 0;
    if (m.n_head_kv == 0) m.n_head_kv = m.n_head;
    gguf_free(g);
    return !m.arch.empty();
}

struct Plan {
    int32_t n_ctx = 0;
    int32_t n_gpu_layers = 0;
};

// Estimate memory and decide context size + how many layers go to VRAM.
brw_status plan_memory(const brw_model_params & p, const GgufMeta & meta, int64_t model_bytes,
                       bool encrypted, Plan & plan) {
    brw_device_info dev;
    query_device(dev);

    const int64_t n_layer   = meta.n_layer > 0 ? meta.n_layer : 32;
    const int64_t head_dim  = (meta.n_embd > 0 && meta.n_head > 0) ? meta.n_embd / meta.n_head : 128;
    const int64_t kv_per_tok = 2 /*K,V*/ * n_layer * head_dim * std::max<int64_t>(1, meta.n_head_kv) * 2 /*f16*/;
    const int64_t overhead  = 300ll << 20; // compute buffers, scratch, runtime
    const int64_t layer_bytes = model_bytes / (n_layer + 1);

    int64_t n_ctx = p.n_ctx > 0 ? p.n_ctx : std::min<int64_t>(meta.n_ctx_train > 0 ? meta.n_ctx_train : 4096, 4096);

    // --- GPU placement -------------------------------------------------------
    const bool gpu_ok = dev.gpu_count > 0 && llama_supports_gpu_offload();
    if (p.device == BRW_DEVICE_GPU && !gpu_ok) {
        return fail(BRW_ERR_UNSUPPORTED, "BRW_DEVICE_GPU requested but no usable GPU was found");
    }

    int64_t gpu_layers = 0;
    if (p.device != BRW_DEVICE_CPU && gpu_ok) {
        if (p.n_gpu_layers != BRW_GPU_LAYERS_AUTO) {
            gpu_layers = p.n_gpu_layers < 0 ? n_layer : std::min<int64_t>(p.n_gpu_layers, n_layer);
        } else if (dev.gpu_unified_memory) {
            gpu_layers = n_layer; // same physical memory: GPU is pure speed-up
        } else {
            const int64_t vram_budget = int64_t(double(dev.vram_free_bytes) * 0.9) - overhead;
            const int64_t full = model_bytes + kv_per_tok * n_ctx;
            if (full <= vram_budget) {
                gpu_layers = n_layer;
            } else if (vram_budget > 0 && layer_bytes > 0) {
                const int64_t per_layer = layer_bytes + kv_per_tok * n_ctx / n_layer;
                gpu_layers = std::clamp<int64_t>(vram_budget / per_layer, 0, n_layer);
            }
        }
    }

    // --- RAM check -------------------------------------------------------------
    int64_t budget;
    if (p.memory_budget_bytes > 0)       budget = p.memory_budget_bytes;
    else if (p.memory_budget_bytes == 0) budget = int64_t(double(dev.ram_available_bytes) * 0.8);
    else                                 budget = INT64_MAX;

    auto ram_needed = [&](int64_t ctx) {
        const double on_cpu = dev.gpu_unified_memory ? 1.0 : 1.0 - double(gpu_layers) / double(n_layer);
        int64_t need = int64_t(double(model_bytes + kv_per_tok * ctx) * on_cpu) + overhead;
        if (encrypted) need += model_bytes; // decrypted copy held while loading
        return need;
    };

    if (p.n_ctx <= 0) {
        while (n_ctx > 512 && ram_needed(n_ctx) > budget) n_ctx /= 2;
    }
    if (ram_needed(n_ctx) > budget) {
        char msg[256];
        snprintf(msg, sizeof msg,
                 "model needs about %lld MB of RAM but the budget is %lld MB (available %lld MB); "
                 "use a smaller / more quantized model or a smaller n_ctx",
                 (long long) (ram_needed(n_ctx) >> 20), (long long) (budget >> 20),
                 (long long) (dev.ram_available_bytes >> 20));
        return fail(BRW_ERR_OUT_OF_MEMORY, msg);
    }

    plan.n_ctx        = int32_t(n_ctx);
    plan.n_gpu_layers = int32_t(gpu_layers >= n_layer ? -1 : gpu_layers);
    return BRW_OK;
}

#if defined(_WIN32)
// Windows has no fmemopen(). Use a delete-on-close temporary file that the
// OS keeps in the file cache when possible. See README "Security notes".
FILE * memory_file(const std::vector<uint8_t> & data) {
    wchar_t dir[MAX_PATH + 1], path[MAX_PATH + 1];
    if (!GetTempPathW(MAX_PATH, dir) || !GetTempFileNameW(dir, L"brw", 0, path)) return nullptr;
    HANDLE h = CreateFileW(path, GENERIC_READ | GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS,
                           FILE_ATTRIBUTE_TEMPORARY | FILE_FLAG_DELETE_ON_CLOSE, nullptr);
    if (h == INVALID_HANDLE_VALUE) return nullptr;
    size_t off = 0;
    while (off < data.size()) {
        DWORD chunk = DWORD(std::min<size_t>(data.size() - off, 1u << 30)), written = 0;
        if (!WriteFile(h, data.data() + off, chunk, &written, nullptr) || written == 0) { CloseHandle(h); return nullptr; }
        off += written;
    }
    SetFilePointer(h, 0, nullptr, FILE_BEGIN);
    int fd = _open_osfhandle(intptr_t(h), _O_RDONLY | _O_BINARY);
    if (fd < 0) { CloseHandle(h); return nullptr; }
    FILE * f = _fdopen(fd, "rb");
    if (!f) _close(fd);
    return f;
}
#else
FILE * memory_file(std::vector<uint8_t> & data) {
    return fmemopen(data.data(), data.size(), "rb");
}
#endif

brw_status finish_load(llama_model * lm, const GgufMeta & meta, const Plan & plan,
                       const brw_model_params & p, brw_model ** out) {
    auto m = std::make_unique<brw_model>();
    m->model        = lm;
    m->vocab        = llama_model_get_vocab(lm);
    m->meta         = meta;
    m->n_ctx        = plan.n_ctx;
    m->n_threads    = p.n_threads > 0 ? p.n_threads : default_threads();
    m->n_gpu_layers = plan.n_gpu_layers < 0 ? llama_model_n_layer(lm) : plan.n_gpu_layers;
    m->task_cancel_flags.a = &m->cancel;

    if (const char * t = llama_model_chat_template(lm, nullptr)) {
        // Check the built-in template engine understands it.
        llama_chat_message probe{"user", "hi"};
        if (llama_chat_apply_template(t, &probe, 1, true, nullptr, 0) > 0) {
            m->chat_template = t;
            m->has_template  = true;
        }
    }
    *out = m.release();
    return BRW_OK;
}

llama_model_params make_llama_params(const Plan & plan, bool mmap) {
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = plan.n_gpu_layers;
    mp.load_mode    = mmap ? LLAMA_LOAD_MODE_MMAP : LLAMA_LOAD_MODE_NONE;
    return mp;
}

int64_t path_size(const char * path) {
#if defined(_WIN32)
    int wlen = MultiByteToWideChar(CP_UTF8, 0, path, -1, nullptr, 0);
    std::wstring w(wlen, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, path, -1, w.data(), wlen);
    WIN32_FILE_ATTRIBUTE_DATA d;
    if (!GetFileAttributesExW(w.c_str(), GetFileExInfoStandard, &d)) return -1;
    return (int64_t(d.nFileSizeHigh) << 32) | d.nFileSizeLow;
#else
    FILE * f = fopen(path, "rb");
    if (!f) return -1;
    fseeko(f, 0, SEEK_END);
    int64_t n = ftello(f);
    fclose(f);
    return n;
#endif
}

} // namespace

extern "C" {

brw_status brw_model_load(const char * path, const brw_model_params * params, brw_model ** out_model) {
    if (!path || !out_model) return fail(BRW_ERR_INVALID_ARG, "path and out_model are required");
    *out_model = nullptr;
    clear_error();
    ensure_init();
    const brw_model_params p = params ? *params : brw_model_default_params();

    const int64_t size = path_size(path);
    if (size <= 0) return fail(BRW_ERR_IO, std::string("cannot read model file: ") + path);

    GgufMeta meta;
    gguf_init_params gp{true, nullptr};
    if (!read_meta(gguf_init_from_file(path, gp), meta)) {
        return fail(BRW_ERR_MODEL_LOAD, "not a valid GGUF model (an encrypted model must be opened with brw_model_load_encrypted)");
    }

    Plan plan;
    if (brw_status st = plan_memory(p, meta, size, false, plan); st != BRW_OK) return st;

    llama_model * lm = llama_model_load_from_file(path, make_llama_params(plan, p.use_mmap));
    if (!lm) return fail(BRW_ERR_MODEL_LOAD, "failed to load model (unsupported architecture or corrupted file)");
    return finish_load(lm, meta, plan, p, out_model);
}

brw_status brw_model_load_encrypted(const char * path, const uint8_t key[32], const brw_model_params * params,
                                    brw_model ** out_model) {
    if (!path || !key || !out_model) return fail(BRW_ERR_INVALID_ARG, "path, key and out_model are required");
    *out_model = nullptr;
    clear_error();
    ensure_init();
    const brw_model_params p = params ? *params : brw_model_default_params();

    const int64_t enc_size = path_size(path);
    if (enc_size <= 0) return fail(BRW_ERR_IO, std::string("cannot read model file: ") + path);

    // Check memory before decrypting (≈2x model size at peak).
    {
        int64_t total = 0, avail = 0;
        query_ram(total, avail);
        if (p.memory_budget_bytes >= 0 && enc_size * 2 > avail) {
            return fail(BRW_ERR_OUT_OF_MEMORY, "not enough free RAM to decrypt the model (needs about 2x its size)");
        }
    }

    std::vector<uint8_t> plain;
    if (brw_status st = decrypt_file(path, key, plain); st != BRW_OK) return st;

    struct Wipe {
        std::vector<uint8_t> & v;
        ~Wipe() { secure_zero(v.data(), v.size()); v.clear(); v.shrink_to_fit(); }
    } wipe{plain};

    GgufMeta meta;
    gguf_init_params gp{true, nullptr};
    if (!read_meta(gguf_init_from_buffer(plain.data(), plain.size(), gp), meta)) {
        return fail(BRW_ERR_MODEL_LOAD, "decrypted data is not a valid GGUF model");
    }

    Plan plan;
    if (brw_status st = plan_memory(p, meta, int64_t(plain.size()), true, plan); st != BRW_OK) return st;

    FILE * f = memory_file(plain);
    if (!f) return fail(BRW_ERR_INTERNAL, "failed to open decrypted model in memory");
    // Weights are copied into engine buffers, so the plaintext buffer can be
    // wiped as soon as loading returns.
    llama_model * lm = llama_model_load_from_file_ptr(f, make_llama_params(plan, false));
    fclose(f);
    if (!lm) return fail(BRW_ERR_MODEL_LOAD, "failed to load decrypted model");
    return finish_load(lm, meta, plan, p, out_model);
}

void brw_model_free(brw_model * model) { delete model; }

void brw_model_cancel(brw_model * model) { if (model) model->cancel = true; }

brw_status brw_model_get_info(const brw_model * m, brw_model_info * out) {
    if (!m || !out) return fail(BRW_ERR_INVALID_ARG, "model and out are required");
    memset(out, 0, sizeof *out);
    snprintf(out->architecture, sizeof out->architecture, "%s", m->meta.arch.c_str());
    if (!m->meta.name.empty()) snprintf(out->name, sizeof out->name, "%s", m->meta.name.c_str());
    else llama_model_desc(m->model, out->name, sizeof out->name);
    out->n_params          = int64_t(llama_model_n_params(m->model));
    out->size_bytes        = int64_t(llama_model_size(m->model));
    out->n_layers          = llama_model_n_layer(m->model);
    out->n_gpu_layers      = m->n_gpu_layers;
    out->n_ctx             = m->n_ctx;
    out->n_ctx_train       = llama_model_n_ctx_train(m->model);
    out->n_embd            = llama_model_n_embd(m->model);
    out->has_chat_template = m->has_template;
    return BRW_OK;
}

brw_status brw_generate_key(uint8_t out_key[32]) {
    if (!out_key) return fail(BRW_ERR_INVALID_ARG, "out_key is NULL");
    return random_bytes(out_key, 32) ? BRW_OK : fail(BRW_ERR_INTERNAL, "OS random generator failed");
}

brw_status brw_encrypt_model_file(const char * in_path, const char * out_path, const uint8_t key[32]) {
    if (!in_path || !out_path || !key) return fail(BRW_ERR_INVALID_ARG, "in_path, out_path and key are required");
    clear_error();
    return encrypt_file(in_path, out_path, key);
}

} // extern "C"

// ============================================================================
// generation core
// ============================================================================

namespace {

CtxPtr make_context(brw_model * m, CancelFlags * flags, bool embeddings = false) {
    llama_context_params cp = llama_context_default_params();
    cp.n_threads       = m->n_threads;
    cp.n_threads_batch = m->n_threads;
    if (embeddings) {
        const int32_t n = std::min<int32_t>(m->n_ctx, 2048);
        cp.n_ctx = cp.n_batch = cp.n_ubatch = uint32_t(n);
        cp.embeddings   = true;
        cp.pooling_type = m->meta.has_pooling ? LLAMA_POOLING_TYPE_UNSPECIFIED : LLAMA_POOLING_TYPE_MEAN;
    } else {
        cp.n_ctx   = uint32_t(m->n_ctx);
        cp.n_batch = cp.n_ubatch = 512;
    }
    cp.no_perf             = true;
    cp.abort_callback      = abort_cb;
    cp.abort_callback_data = flags;
    return CtxPtr(llama_init_from_model(m->model, cp));
}

brw_status tokenize(const llama_vocab * vocab, const std::string & text, bool add_special,
                    std::vector<llama_token> & out) {
    int32_t n = -llama_tokenize(vocab, text.data(), int32_t(text.size()), nullptr, 0, add_special, true);
    if (n < 0) n = -n;
    out.resize(size_t(n));
    if (n == 0) return BRW_OK;
    if (llama_tokenize(vocab, text.data(), int32_t(text.size()), out.data(), n, add_special, true) < 0) {
        return fail(BRW_ERR_TOKENIZE, "failed to tokenize input");
    }
    return BRW_OK;
}

// Feed tokens into the KV cache starting at n_past. Logits for the last one.
brw_status feed(llama_context * ctx, llama_batch_ext * batch, const std::vector<llama_token> & toks,
                int32_t & n_past, const CancelFlags & flags) {
    const size_t n_batch = llama_n_batch(ctx);
    for (size_t i = 0; i < toks.size(); i += n_batch) {
        if (flags.cancelled()) return fail(BRW_ERR_CANCELLED, "cancelled");
        const size_t n = std::min(n_batch, toks.size() - i);
        llama_batch_ext_clear(batch);
        for (size_t j = 0; j < n; ++j) {
            const int32_t idx = llama_batch_ext_add_token(batch, 0, toks[i + j]);
            const llama_pos pos = n_past + llama_pos(j);
            llama_batch_ext_set_pos(batch, idx, &pos);
        }
        if (i + n == toks.size()) llama_batch_ext_set_output_logits(batch, int32_t(n - 1), true);
        const int32_t rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
        if (rc == 2 || flags.cancelled()) return fail(BRW_ERR_CANCELLED, "cancelled");
        if (rc == 1) return fail(BRW_ERR_CONTEXT_FULL, "context is full");
        if (rc != 0) return fail(BRW_ERR_DECODE, "decode failed (" + std::to_string(rc) + ")");
        n_past += int32_t(n);
    }
    return BRW_OK;
}

brw_status make_sampler(const brw_model * m, const brw_gen_params & p, SmplPtr & out) {
    auto sp = llama_sampler_chain_default_params();
    sp.no_perf = true;
    SmplPtr chain(llama_sampler_chain_init(sp));
    if (p.repeat_penalty > 0.f && p.repeat_penalty != 1.f) {
        llama_sampler_chain_add(chain.get(), llama_sampler_init_penalties(llama_vocab_n_tokens(m->vocab), 64, p.repeat_penalty, 0.f, 0.f));
    }
    if (p.grammar && *p.grammar) {
        llama_sampler * g = llama_sampler_init_grammar(m->vocab, p.grammar, "root");
        if (!g) return fail(BRW_ERR_GRAMMAR, "invalid GBNF grammar");
        llama_sampler_chain_add(chain.get(), g);
    }
    if (p.temperature <= 0.f) {
        llama_sampler_chain_add(chain.get(), llama_sampler_init_greedy());
    } else {
        if (p.top_k > 0)                   llama_sampler_chain_add(chain.get(), llama_sampler_init_top_k(p.top_k));
        if (p.top_p > 0.f && p.top_p < 1.f) llama_sampler_chain_add(chain.get(), llama_sampler_init_top_p(p.top_p, 1));
        if (p.min_p > 0.f)                 llama_sampler_chain_add(chain.get(), llama_sampler_init_min_p(p.min_p, 1));
        llama_sampler_chain_add(chain.get(), llama_sampler_init_temp(p.temperature));
        llama_sampler_chain_add(chain.get(), llama_sampler_init_dist(p.seed ? p.seed : LLAMA_DEFAULT_SEED));
    }
    out = std::move(chain);
    return BRW_OK;
}

// Run prompt + generation. `n_past` is updated to the new KV length.
// `reserve` = tokens that must stay free for the reply.
brw_status generate(brw_model * m, llama_context * ctx, const std::string & prompt, bool add_special,
                    int32_t & n_past, const brw_gen_params & p, brw_token_callback cb, void * ud,
                    const CancelFlags & flags, std::string & out, int32_t reserve = 1) {
    out.clear();
    std::vector<llama_token> toks;
    if (brw_status st = tokenize(m->vocab, prompt, add_special, toks); st != BRW_OK) return st;
    if (toks.empty()) return fail(BRW_ERR_INVALID_ARG, "empty prompt");

    const int32_t n_ctx = int32_t(llama_n_ctx(ctx));
    if (n_past + int32_t(toks.size()) + std::max(1, reserve) > n_ctx) {
        return fail(BRW_ERR_CONTEXT_FULL, "input (" + std::to_string(toks.size()) + " tokens) does not fit the context of " +
                                              std::to_string(n_ctx) + " tokens");
    }

    SmplPtr smpl;
    if (brw_status st = make_sampler(m, p, smpl); st != BRW_OK) return st;

    BatchPtr batch(llama_batch_ext_init(ctx));
    if (brw_status st = feed(ctx, batch.get(), toks, n_past, flags); st != BRW_OK) return st;

    std::string pending; // bytes not yet emitted (incomplete UTF-8)
    const int32_t max_tokens = p.max_tokens > 0 ? p.max_tokens : 512;
    bool stopped_by_user = false;
    for (int32_t i = 0; i < max_tokens; ++i) {
        if (flags.cancelled()) return fail(BRW_ERR_CANCELLED, "cancelled");
        const llama_token tok = llama_sampler_sample(smpl.get(), ctx, -1);
        if (llama_vocab_is_eog(m->vocab, tok)) break;

        char buf[256];
        const int32_t n = llama_token_to_piece(m->vocab, tok, buf, sizeof buf, 0, false);
        if (n > 0) {
            pending.append(buf, size_t(n));
            const size_t keep = utf8_incomplete_tail(pending);
            if (pending.size() > keep) {
                std::string piece = pending.substr(0, pending.size() - keep);
                pending.erase(0, pending.size() - keep);
                out += piece;
                if (cb && !cb(piece.c_str(), ud)) { stopped_by_user = true; }
            }
        }
        if (stopped_by_user) break;
        if (n_past + 1 >= n_ctx) break; // out of room: return what we have

        if (brw_status st = feed(ctx, batch.get(), {tok}, n_past, flags); st != BRW_OK) return st;
    }
    if (!pending.empty() && !stopped_by_user) {
        out += pending;
        if (cb) cb(pending.c_str(), ud);
    }
    return BRW_OK;
}

std::string apply_template(const brw_model * m, const std::vector<std::pair<std::string, std::string>> & msgs,
                           bool add_assistant) {
    std::vector<llama_chat_message> cm;
    size_t total = 0;
    for (const auto & [role, content] : msgs) {
        cm.push_back({role.c_str(), content.c_str()});
        total += role.size() + content.size();
    }
    const char * tmpl = m->has_template ? m->chat_template.c_str() : "chatml";
    std::vector<char> buf(total * 2 + 256);
    int32_t n = llama_chat_apply_template(tmpl, cm.data(), cm.size(), add_assistant, buf.data(), int32_t(buf.size()));
    if (n > int32_t(buf.size())) {
        buf.resize(size_t(n) + 1);
        n = llama_chat_apply_template(tmpl, cm.data(), cm.size(), add_assistant, buf.data(), int32_t(buf.size()));
    }
    if (n < 0) return {};
    return std::string(buf.data(), size_t(n));
}

// One-shot instruction on the model's shared task context.
brw_status run_task(brw_model * m, const std::string & system, const std::string & user,
                    const brw_gen_params & p, std::string & out) {
    std::lock_guard<std::mutex> lock(m->mtx);
    m->cancel = false;
    if (!m->task_ctx) {
        m->task_ctx = make_context(m, &m->task_cancel_flags);
        if (!m->task_ctx) return fail(BRW_ERR_CONTEXT, "failed to create inference context (out of memory?)");
    }
    llama_memory_clear(llama_get_memory(m->task_ctx.get()), true);

    std::vector<std::pair<std::string, std::string>> msgs;
    if (!system.empty()) msgs.emplace_back("system", system);
    msgs.emplace_back("user", user);
    const std::string prompt = apply_template(m, msgs, true);
    if (prompt.empty()) return fail(BRW_ERR_INTERNAL, "failed to apply chat template");

    int32_t n_past = 0;
    return generate(m, m->task_ctx.get(), prompt, true, n_past, p, nullptr, nullptr, m->task_cancel_flags, out);
}

brw_gen_params task_params(int32_t max_tokens) {
    brw_gen_params p = brw_gen_default_params();
    p.temperature    = 0.f; // deterministic
    p.repeat_penalty = 1.05f;
    p.max_tokens     = max_tokens;
    return p;
}

std::string trim(std::string s) {
    const char * ws = " \t\r\n";
    s.erase(0, s.find_first_not_of(ws));
    const size_t e = s.find_last_not_of(ws);
    s.erase(e == std::string::npos ? 0 : e + 1);
    return s;
}

brw_status return_text(const std::string & s, char ** out) {
    if (!out) return BRW_OK;
    *out = dup_string(s);
    return *out ? BRW_OK : fail(BRW_ERR_OUT_OF_MEMORY, "allocation failed");
}

} // namespace

// ============================================================================
// public generation / session / task API
// ============================================================================

extern "C" {

brw_status brw_complete(brw_model * m, const char * prompt, const brw_gen_params * params,
                        brw_token_callback on_token, void * user_data, char ** out_text) {
    if (out_text) *out_text = nullptr;
    if (!m || !prompt) return fail(BRW_ERR_INVALID_ARG, "model and prompt are required");
    clear_error();
    const brw_gen_params p = params ? *params : brw_gen_default_params();
    std::lock_guard<std::mutex> lock(m->mtx);
    m->cancel = false;
    if (!m->task_ctx) {
        m->task_ctx = make_context(m, &m->task_cancel_flags);
        if (!m->task_ctx) return fail(BRW_ERR_CONTEXT, "failed to create inference context (out of memory?)");
    }
    llama_memory_clear(llama_get_memory(m->task_ctx.get()), true);
    int32_t n_past = 0;
    std::string out;
    brw_status st = generate(m, m->task_ctx.get(), prompt, true, n_past, p, on_token, user_data, m->task_cancel_flags, out);
    if (st != BRW_OK) return st;
    return return_text(out, out_text);
}

brw_status brw_session_create(brw_model * m, const char * system_prompt, brw_session ** out) {
    if (!m || !out) return fail(BRW_ERR_INVALID_ARG, "model and out_session are required");
    *out = nullptr;
    clear_error();
    auto s = std::make_unique<brw_session>();
    s->m = m;
    s->flags.a = &s->cancel;
    s->flags.b = &m->cancel;
    s->ctx = make_context(m, &s->flags);
    if (!s->ctx) return fail(BRW_ERR_CONTEXT, "failed to create session context (out of memory?)");
    if (system_prompt && *system_prompt) s->system_prompt = system_prompt;
    brw_session_reset(s.get());
    *out = s.release();
    return BRW_OK;
}

void brw_session_free(brw_session * s) { delete s; }

void brw_session_cancel(brw_session * s) { if (s) s->cancel = true; }

void brw_session_reset(brw_session * s) {
    if (!s) return;
    llama_memory_clear(llama_get_memory(s->ctx.get()), true);
    s->messages.clear();
    if (!s->system_prompt.empty()) s->messages.emplace_back("system", s->system_prompt);
    s->fed.clear();
    s->n_past = 0;
}

brw_status brw_session_chat(brw_session * s, const char * user_message, const brw_gen_params * params,
                            brw_token_callback on_token, void * user_data, char ** out_text) {
    if (out_text) *out_text = nullptr;
    if (!s || !user_message) return fail(BRW_ERR_INVALID_ARG, "session and user_message are required");
    clear_error();
    s->cancel = false;
    s->m->cancel = false;
    const brw_gen_params p = params ? *params : brw_gen_default_params();

    s->messages.emplace_back("user", user_message);
    const int32_t n_ctx   = int32_t(llama_n_ctx(s->ctx.get()));
    const int32_t reserve = std::max<int32_t>(16, std::min<int32_t>(p.max_tokens > 0 ? p.max_tokens : 512, n_ctx / 4));
    const size_t  first   = s->system_prompt.empty() ? 0 : 1; // never drop the system prompt

    std::string full, reply;
    brw_status st = BRW_OK;
    for (;;) {
        full = apply_template(s->m, s->messages, true);
        if (full.empty()) { s->messages.pop_back(); return fail(BRW_ERR_INTERNAL, "failed to apply chat template"); }

        // Only feed what is new since the last turn. If the template
        // re-rendered earlier turns differently, start from a clean cache.
        std::string delta;
        if (!s->fed.empty() && full.compare(0, s->fed.size(), s->fed) == 0) {
            delta = full.substr(s->fed.size());
        } else {
            llama_memory_clear(llama_get_memory(s->ctx.get()), true);
            s->n_past = 0;
            s->fed.clear();
            delta = full;
        }

        const int32_t n_past_before = s->n_past;
        st = generate(s->m, s->ctx.get(), delta, s->n_past == 0, s->n_past, p, on_token, user_data, s->flags, reply, reserve);
        if (st == BRW_OK) break;

        // Roll back this attempt so the session stays usable.
        llama_memory_seq_rm(llama_get_memory(s->ctx.get()), 0, n_past_before, -1);
        s->n_past = n_past_before;

        // Conversation too long: drop the oldest user/assistant turn and
        // re-process the shorter history. Give up when only the new message is left.
        if (st == BRW_ERR_CONTEXT_FULL && s->messages.size() > first + 1) {
            const size_t drop = std::min<size_t>(2, s->messages.size() - first - 1);
            s->messages.erase(s->messages.begin() + long(first), s->messages.begin() + long(first + drop));
            s->fed.clear(); // force a full re-render
            continue;
        }
        s->messages.pop_back();
        if (st == BRW_ERR_CONTEXT_FULL) {
            return fail(st, "message is too long for the context of " + std::to_string(n_ctx) +
                                " tokens (with room for the reply); shorten it or load the model with a larger n_ctx");
        }
        return st;
    }
    s->fed = full + reply;
    s->messages.emplace_back("assistant", reply);
    return return_text(reply, out_text);
}

brw_status brw_summarize(brw_model * m, const char * text, int32_t max_words, char ** out) {
    if (out) *out = nullptr;
    if (!m || !text || !out) return fail(BRW_ERR_INVALID_ARG, "model, text and out_text are required");
    clear_error();
    std::string instr = "Summarize the following text";
    if (max_words > 0) instr += " in at most " + std::to_string(max_words) + " words";
    instr += ". Reply with the summary only.\n\nText:\n";
    std::string res;
    const int32_t budget = max_words > 0 ? std::max(32, max_words * 2) : 400;
    if (brw_status st = run_task(m, "You are a precise assistant that writes faithful summaries.", instr + text,
                                 task_params(budget), res); st != BRW_OK) return st;
    return return_text(trim(res), out);
}

brw_status brw_classify(brw_model * m, const char * text, const char * const * labels, size_t n_labels,
                        int32_t * out_index) {
    if (!m || !text || !labels || n_labels == 0 || !out_index) {
        return fail(BRW_ERR_INVALID_ARG, "model, text, labels and out_index are required");
    }
    clear_error();
    *out_index = -1;
    std::vector<std::string> opts;
    std::string list;
    for (size_t i = 0; i < n_labels; ++i) {
        if (!labels[i] || !*labels[i]) return fail(BRW_ERR_INVALID_ARG, "labels must be non-empty strings");
        opts.emplace_back(labels[i]);
        list += (i ? ", " : "") + std::string(labels[i]);
    }
    const std::string grammar = grammar_choice(opts);
    brw_gen_params p = task_params(64);
    p.repeat_penalty = 1.f;
    p.grammar = grammar.c_str();
    std::string res;
    const std::string user = "Classify the text into exactly one of these categories: " + list +
                             ".\nAnswer with the category name only.\n\nText:\n" + text;
    if (brw_status st = run_task(m, "You are a text classifier.", user, p, res); st != BRW_OK) return st;
    res = trim(res);
    for (size_t i = 0; i < opts.size(); ++i) {
        if (res == opts[i]) { *out_index = int32_t(i); return BRW_OK; }
    }
    return fail(BRW_ERR_INTERNAL, "model output did not match a label: " + res);
}

brw_status brw_extract_json(brw_model * m, const char * text, const char * const * fields, size_t n_fields,
                            const char * instruction, char ** out) {
    if (out) *out = nullptr;
    if (!m || !text || !out || (n_fields && !fields)) return fail(BRW_ERR_INVALID_ARG, "model, text and out_json are required");
    clear_error();
    std::vector<std::string> keys;
    std::string key_list;
    for (size_t i = 0; i < n_fields; ++i) {
        if (!fields[i] || !*fields[i]) return fail(BRW_ERR_INVALID_ARG, "field names must be non-empty");
        keys.emplace_back(fields[i]);
        key_list += (i ? ", " : "") + std::string("\"") + fields[i] + "\"";
    }
    const std::string grammar = grammar_json_object(keys);
    brw_gen_params p = task_params(1024);
    p.repeat_penalty = 1.f;
    p.grammar = grammar.c_str();

    std::string user = "Extract information from the text below and return it as a single JSON object";
    if (!keys.empty()) user += " with the keys " + key_list + ". Use null when a value is not present";
    user += ".";
    if (instruction && *instruction) user += "\n" + std::string(instruction);
    user += "\n\nText:\n" + std::string(text);
    std::string res;
    if (brw_status st = run_task(m, "You extract structured data and reply with JSON only.", user, p, res); st != BRW_OK) return st;
    return return_text(trim(res), out);
}

brw_status brw_translate(brw_model * m, const char * text, const char * target_language, char ** out) {
    if (out) *out = nullptr;
    if (!m || !text || !target_language || !out) return fail(BRW_ERR_INVALID_ARG, "model, text, target_language and out_text are required");
    clear_error();
    const std::string user = "Translate the following text into " + std::string(target_language) +
                             ". Reply with the translation only.\n\nText:\n" + text;
    std::string res;
    if (brw_status st = run_task(m, "You are a professional translator.", user, task_params(1024), res); st != BRW_OK) return st;
    return return_text(trim(res), out);
}

brw_status brw_answer(brw_model * m, const char * question, const char * context, char ** out) {
    if (out) *out = nullptr;
    if (!m || !question || !context || !out) return fail(BRW_ERR_INVALID_ARG, "model, question, context and out_text are required");
    clear_error();
    const std::string user = "Answer the question using only the context below. If the answer is not in the context, "
                             "say \"I don't know\".\n\nContext:\n" + std::string(context) +
                             "\n\nQuestion: " + question;
    std::string res;
    if (brw_status st = run_task(m, "You answer questions accurately and concisely.", user, task_params(512), res); st != BRW_OK) return st;
    return return_text(trim(res), out);
}

brw_status brw_embed(brw_model * m, const char * text, float * out_vec, int32_t capacity, int32_t * out_dim) {
    if (!m || !text || !out_dim) return fail(BRW_ERR_INVALID_ARG, "model, text and out_dim are required");
    clear_error();
    const int32_t dim = llama_model_n_embd_out(m->model) > 0 ? llama_model_n_embd_out(m->model) : llama_model_n_embd(m->model);
    *out_dim = dim;
    if (!out_vec) return BRW_OK;
    if (capacity < dim) return fail(BRW_ERR_INVALID_ARG, "out_vec too small; need " + std::to_string(dim) + " floats");

    std::lock_guard<std::mutex> lock(m->mtx);
    m->cancel = false;
    if (!m->embd_ctx) {
        m->embd_ctx = make_context(m, &m->task_cancel_flags, true);
        if (!m->embd_ctx) return fail(BRW_ERR_CONTEXT, "failed to create embedding context");
    }
    llama_context * ctx = m->embd_ctx.get();
    llama_memory_clear(llama_get_memory(ctx), true);

    std::vector<llama_token> toks;
    if (brw_status st = tokenize(m->vocab, text, true, toks); st != BRW_OK) return st;
    if (toks.empty()) return fail(BRW_ERR_INVALID_ARG, "empty text");
    const size_t max_toks = llama_n_batch(ctx);
    if (toks.size() > max_toks) toks.resize(max_toks); // truncate long input

    BatchPtr batch(llama_batch_ext_init(ctx));
    for (size_t i = 0; i < toks.size(); ++i) {
        const int32_t idx = llama_batch_ext_add_token(batch.get(), 0, toks[i]);
        const llama_pos pos = llama_pos(i);
        llama_batch_ext_set_pos(batch.get(), idx, &pos);
        llama_batch_ext_set_output_embd(batch.get(), idx, true);
    }
    const int32_t rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
    if (rc != 0) return fail(rc == 2 ? BRW_ERR_CANCELLED : BRW_ERR_DECODE, "embedding decode failed");

    const float * e = llama_get_embeddings_seq(ctx, 0);
    if (!e) return fail(BRW_ERR_UNSUPPORTED, "model did not produce sequence embeddings");
    double norm = 0;
    for (int32_t i = 0; i < dim; ++i) norm += double(e[i]) * e[i];
    const float inv = norm > 0 ? float(1.0 / std::sqrt(norm)) : 0.f;
    for (int32_t i = 0; i < dim; ++i) out_vec[i] = e[i] * inv;
    return BRW_OK;
}

} // extern "C"
