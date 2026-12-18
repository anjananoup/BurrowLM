// JNI bridge between io.github.anjananoup.burrowlm (Kotlin) and the burrowlm C API.

#include <jni.h>

#include "burrowlm/burrowlm.h"

#include <string>
#include <vector>

namespace {

// ---- string conversion (JNI's *UTF functions use "modified UTF-8", which
// mangles emoji, so convert real UTF-8 <-> UTF-16 by hand) -------------------

std::string to_utf8(JNIEnv * env, jstring s) {
    if (!s) return {};
    const jsize n = env->GetStringLength(s);
    const jchar * c = env->GetStringChars(s, nullptr);
    std::string out;
    out.reserve(size_t(n));
    for (jsize i = 0; i < n; ++i) {
        uint32_t cp = c[i];
        if (cp >= 0xD800 && cp <= 0xDBFF && i + 1 < n && c[i + 1] >= 0xDC00 && c[i + 1] <= 0xDFFF) {
            cp = 0x10000 + ((cp - 0xD800) << 10) + (c[++i] - 0xDC00);
        }
        if (cp < 0x80) out += char(cp);
        else if (cp < 0x800) { out += char(0xC0 | (cp >> 6)); out += char(0x80 | (cp & 0x3F)); }
        else if (cp < 0x10000) { out += char(0xE0 | (cp >> 12)); out += char(0x80 | ((cp >> 6) & 0x3F)); out += char(0x80 | (cp & 0x3F)); }
        else { out += char(0xF0 | (cp >> 18)); out += char(0x80 | ((cp >> 12) & 0x3F)); out += char(0x80 | ((cp >> 6) & 0x3F)); out += char(0x80 | (cp & 0x3F)); }
    }
    env->ReleaseStringChars(s, c);
    return out;
}

jstring to_jstring(JNIEnv * env, const char * s) {
    std::vector<jchar> u;
    const auto * p = reinterpret_cast<const unsigned char *>(s ? s : "");
    while (*p) {
        uint32_t cp;
        int extra;
        if (*p < 0x80) { cp = *p; extra = 0; }
        else if ((*p & 0xE0) == 0xC0) { cp = *p & 0x1F; extra = 1; }
        else if ((*p & 0xF0) == 0xE0) { cp = *p & 0x0F; extra = 2; }
        else { cp = *p & 0x07; extra = 3; }
        ++p;
        for (int i = 0; i < extra && (*p & 0xC0) == 0x80; ++i, ++p) cp = (cp << 6) | (*p & 0x3F);
        if (cp >= 0x10000) {
            cp -= 0x10000;
            u.push_back(jchar(0xD800 + (cp >> 10)));
            u.push_back(jchar(0xDC00 + (cp & 0x3FF)));
        } else {
            u.push_back(jchar(cp));
        }
    }
    return env->NewString(u.data(), jsize(u.size()));
}

// Throws io.github.anjananoup.burrowlm.LLMException(code, message). Returns true if thrown.
bool throw_if_error(JNIEnv * env, brw_status st) {
    if (st == BRW_OK) return false;
    jclass cls = env->FindClass("io/github/anjananoup/burrowlm/LLMException");
    jmethodID ctor = env->GetMethodID(cls, "<init>", "(ILjava/lang/String;)V");
    jobject ex = env->NewObject(cls, ctor, jint(st), to_jstring(env, brw_last_error()));
    env->Throw(static_cast<jthrowable>(ex));
    return true;
}

jstring take_string(JNIEnv * env, char * s) {
    jstring j = to_jstring(env, s);
    brw_string_free(s);
    return j;
}

struct Callback {
    JNIEnv *  env;
    jobject   obj;
    jmethodID mid;
};

bool on_token(const char * piece, void * ud) {
    auto * cb = static_cast<Callback *>(ud);
    jstring s = to_jstring(cb->env, piece);
    const jboolean keep = cb->env->CallBooleanMethod(cb->obj, cb->mid, s);
    cb->env->DeleteLocalRef(s);
    if (cb->env->ExceptionCheck()) return false; // propagate after return
    return keep == JNI_TRUE;
}

struct GenArgs {
    brw_gen_params p;
    std::string grammar;
};

GenArgs make_gen(JNIEnv * env, jint max_tokens, jfloat temp, jfloat top_p, jint top_k, jfloat min_p,
                 jfloat repeat, jint seed, jstring grammar) {
    GenArgs g;
    g.p = brw_gen_default_params();
    g.p.max_tokens = max_tokens;
    g.p.temperature = temp;
    g.p.top_p = top_p;
    g.p.top_k = top_k;
    g.p.min_p = min_p;
    g.p.repeat_penalty = repeat;
    g.p.seed = uint32_t(seed);
    if (grammar) {
        g.grammar = to_utf8(env, grammar);
        g.p.grammar = g.grammar.c_str();
    }
    return g;
}

std::vector<std::string> to_strings(JNIEnv * env, jobjectArray arr) {
    std::vector<std::string> v;
    if (!arr) return v;
    const jsize n = env->GetArrayLength(arr);
    for (jsize i = 0; i < n; ++i) {
        auto s = static_cast<jstring>(env->GetObjectArrayElement(arr, i));
        v.push_back(to_utf8(env, s));
        env->DeleteLocalRef(s);
    }
    return v;
}

brw_model_params make_model_params(jint device, jint gpu_layers, jint n_ctx, jint threads, jlong budget) {
    brw_model_params p = brw_model_default_params();
    p.device = brw_device_pref(device);
    p.n_gpu_layers = gpu_layers;
    p.n_ctx = n_ctx;
    p.n_threads = threads;
    p.memory_budget_bytes = budget;
    return p;
}

brw_model *   M(jlong h) { return reinterpret_cast<brw_model *>(h); }
brw_session * S(jlong h) { return reinterpret_cast<brw_session *>(h); }

} // namespace

#define JNI_FN(ret, name) extern "C" JNIEXPORT ret JNICALL Java_io_github_anjananoup_burrowlm_Native_##name

JNI_FN(jlong, modelLoad)(JNIEnv * env, jclass, jstring path, jint device, jint gpu_layers, jint n_ctx, jint threads, jlong budget) {
    const brw_model_params p = make_model_params(device, gpu_layers, n_ctx, threads, budget);
    brw_model * m = nullptr;
    if (throw_if_error(env, brw_model_load(to_utf8(env, path).c_str(), &p, &m))) return 0;
    return reinterpret_cast<jlong>(m);
}

JNI_FN(jlong, modelLoadEncrypted)(JNIEnv * env, jclass, jstring path, jbyteArray key, jint device, jint gpu_layers,
                                  jint n_ctx, jint threads, jlong budget) {
    if (!key || env->GetArrayLength(key) != 32) { throw_if_error(env, BRW_ERR_INVALID_ARG); return 0; }
    uint8_t k[32];
    env->GetByteArrayRegion(key, 0, 32, reinterpret_cast<jbyte *>(k));
    const brw_model_params p = make_model_params(device, gpu_layers, n_ctx, threads, budget);
    brw_model * m = nullptr;
    const brw_status st = brw_model_load_encrypted(to_utf8(env, path).c_str(), k, &p, &m);
    brw_secure_zero(k, sizeof k);
    if (throw_if_error(env, st)) return 0;
    return reinterpret_cast<jlong>(m);
}

JNI_FN(void, modelFree)(JNIEnv *, jclass, jlong h) { brw_model_free(M(h)); }
JNI_FN(void, modelCancel)(JNIEnv *, jclass, jlong h) { brw_model_cancel(M(h)); }

// [nLayers, nGpuLayers, nCtx, nCtxTrain, nEmbd], plus name/arch via separate calls
JNI_FN(jlongArray, modelInfoInts)(JNIEnv * env, jclass, jlong h) {
    brw_model_info i;
    brw_model_get_info(M(h), &i);
    const jlong v[] = {i.n_params, i.size_bytes, i.n_layers, i.n_gpu_layers, i.n_ctx, i.n_ctx_train, i.n_embd};
    jlongArray arr = env->NewLongArray(7);
    env->SetLongArrayRegion(arr, 0, 7, v);
    return arr;
}

JNI_FN(jstring, modelInfoName)(JNIEnv * env, jclass, jlong h) {
    brw_model_info i;
    brw_model_get_info(M(h), &i);
    return to_jstring(env, i.name);
}

JNI_FN(jstring, modelInfoArch)(JNIEnv * env, jclass, jlong h) {
    brw_model_info i;
    brw_model_get_info(M(h), &i);
    return to_jstring(env, i.architecture);
}

JNI_FN(jstring, complete)(JNIEnv * env, jclass, jlong h, jstring prompt, jint max_tokens, jfloat temp, jfloat top_p,
                          jint top_k, jfloat min_p, jfloat repeat, jint seed, jstring grammar, jobject callback) {
    GenArgs g = make_gen(env, max_tokens, temp, top_p, top_k, min_p, repeat, seed, grammar);
    Callback cb{env, callback, nullptr};
    if (callback) cb.mid = env->GetMethodID(env->GetObjectClass(callback), "onToken", "(Ljava/lang/String;)Z");
    char * out = nullptr;
    const brw_status st = brw_complete(M(h), to_utf8(env, prompt).c_str(), &g.p, callback ? on_token : nullptr, &cb, &out);
    if (env->ExceptionCheck()) { brw_string_free(out); return nullptr; }
    if (throw_if_error(env, st)) return nullptr;
    return take_string(env, out);
}

JNI_FN(jlong, sessionCreate)(JNIEnv * env, jclass, jlong h, jstring system) {
    brw_session * s = nullptr;
    const std::string sys = to_utf8(env, system);
    if (throw_if_error(env, brw_session_create(M(h), system ? sys.c_str() : nullptr, &s))) return 0;
    return reinterpret_cast<jlong>(s);
}

JNI_FN(void, sessionFree)(JNIEnv *, jclass, jlong s) { brw_session_free(S(s)); }
JNI_FN(void, sessionReset)(JNIEnv *, jclass, jlong s) { brw_session_reset(S(s)); }
JNI_FN(void, sessionCancel)(JNIEnv *, jclass, jlong s) { brw_session_cancel(S(s)); }

JNI_FN(jstring, sessionChat)(JNIEnv * env, jclass, jlong s, jstring msg, jint max_tokens, jfloat temp, jfloat top_p,
                             jint top_k, jfloat min_p, jfloat repeat, jint seed, jstring grammar, jobject callback) {
    GenArgs g = make_gen(env, max_tokens, temp, top_p, top_k, min_p, repeat, seed, grammar);
    Callback cb{env, callback, nullptr};
    if (callback) cb.mid = env->GetMethodID(env->GetObjectClass(callback), "onToken", "(Ljava/lang/String;)Z");
    char * out = nullptr;
    const brw_status st = brw_session_chat(S(s), to_utf8(env, msg).c_str(), &g.p, callback ? on_token : nullptr, &cb, &out);
    if (env->ExceptionCheck()) { brw_string_free(out); return nullptr; }
    if (throw_if_error(env, st)) return nullptr;
    return take_string(env, out);
}

JNI_FN(jstring, summarize)(JNIEnv * env, jclass, jlong h, jstring text, jint max_words) {
    char * out = nullptr;
    if (throw_if_error(env, brw_summarize(M(h), to_utf8(env, text).c_str(), max_words, &out))) return nullptr;
    return take_string(env, out);
}

JNI_FN(jint, classify)(JNIEnv * env, jclass, jlong h, jstring text, jobjectArray labels) {
    const auto v = to_strings(env, labels);
    std::vector<const char *> c;
    for (const auto & s : v) c.push_back(s.c_str());
    int32_t idx = -1;
    if (throw_if_error(env, brw_classify(M(h), to_utf8(env, text).c_str(), c.data(), c.size(), &idx))) return -1;
    return idx;
}

JNI_FN(jstring, extractJson)(JNIEnv * env, jclass, jlong h, jstring text, jobjectArray fields, jstring instruction) {
    const auto v = to_strings(env, fields);
    std::vector<const char *> c;
    for (const auto & s : v) c.push_back(s.c_str());
    const std::string instr = to_utf8(env, instruction);
    char * out = nullptr;
    if (throw_if_error(env, brw_extract_json(M(h), to_utf8(env, text).c_str(), c.empty() ? nullptr : c.data(), c.size(),
                                             instruction ? instr.c_str() : nullptr, &out))) return nullptr;
    return take_string(env, out);
}

JNI_FN(jstring, translate)(JNIEnv * env, jclass, jlong h, jstring text, jstring lang) {
    char * out = nullptr;
    if (throw_if_error(env, brw_translate(M(h), to_utf8(env, text).c_str(), to_utf8(env, lang).c_str(), &out))) return nullptr;
    return take_string(env, out);
}

JNI_FN(jstring, answer)(JNIEnv * env, jclass, jlong h, jstring q, jstring ctx) {
    char * out = nullptr;
    if (throw_if_error(env, brw_answer(M(h), to_utf8(env, q).c_str(), to_utf8(env, ctx).c_str(), &out))) return nullptr;
    return take_string(env, out);
}

JNI_FN(jfloatArray, embed)(JNIEnv * env, jclass, jlong h, jstring text) {
    const std::string t = to_utf8(env, text);
    int32_t dim = 0;
    if (throw_if_error(env, brw_embed(M(h), t.c_str(), nullptr, 0, &dim))) return nullptr;
    std::vector<float> v(static_cast<size_t>(dim));
    if (throw_if_error(env, brw_embed(M(h), t.c_str(), v.data(), dim, &dim))) return nullptr;
    jfloatArray arr = env->NewFloatArray(dim);
    env->SetFloatArrayRegion(arr, 0, dim, v.data());
    return arr;
}

JNI_FN(jbyteArray, generateKey)(JNIEnv * env, jclass) {
    uint8_t k[32];
    if (throw_if_error(env, brw_generate_key(k))) return nullptr;
    jbyteArray arr = env->NewByteArray(32);
    env->SetByteArrayRegion(arr, 0, 32, reinterpret_cast<jbyte *>(k));
    brw_secure_zero(k, sizeof k);
    return arr;
}

JNI_FN(void, encryptModel)(JNIEnv * env, jclass, jstring in, jstring out, jbyteArray key) {
    if (!key || env->GetArrayLength(key) != 32) { throw_if_error(env, BRW_ERR_INVALID_ARG); return; }
    uint8_t k[32];
    env->GetByteArrayRegion(key, 0, 32, reinterpret_cast<jbyte *>(k));
    const brw_status st = brw_encrypt_model_file(to_utf8(env, in).c_str(), to_utf8(env, out).c_str(), k);
    brw_secure_zero(k, sizeof k);
    throw_if_error(env, st);
}

// [ramTotal, ramAvailable, gpuCount, vramTotal, vramFree, unified(0/1)]
JNI_FN(jlongArray, deviceInfo)(JNIEnv * env, jclass) {
    brw_device_info d;
    if (throw_if_error(env, brw_get_device_info(&d))) return nullptr;
    const jlong v[] = {d.ram_total_bytes, d.ram_available_bytes, d.gpu_count, d.vram_total_bytes, d.vram_free_bytes,
                       d.gpu_unified_memory ? 1 : 0};
    jlongArray arr = env->NewLongArray(6);
    env->SetLongArrayRegion(arr, 0, 6, v);
    return arr;
}

JNI_FN(void, setLogLevel)(JNIEnv *, jclass, jint level) { brw_set_log_level(level); }

// ---- document index -----------------------------------------------------------

namespace {
brw_index * I(jlong h) { return reinterpret_cast<brw_index *>(h); }

jobjectArray make_hits(JNIEnv * env, brw_search_hit * hits, int32_t n) {
    jclass cls = env->FindClass("io/github/anjananoup/burrowlm/SearchHit");
    jmethodID ctor = env->GetMethodID(cls, "<init>", "(Ljava/lang/String;Ljava/lang/String;IF)V");
    jobjectArray arr = env->NewObjectArray(n, cls, nullptr);
    for (int32_t i = 0; i < n; ++i) {
        jstring id = to_jstring(env, hits[i].doc_id), text = to_jstring(env, hits[i].text);
        jobject o = env->NewObject(cls, ctor, id, text, jint(hits[i].chunk_index), jfloat(hits[i].score));
        env->SetObjectArrayElement(arr, i, o);
        env->DeleteLocalRef(o);
        env->DeleteLocalRef(id);
        env->DeleteLocalRef(text);
    }
    brw_search_hits_free(hits, n);
    return arr;
}

bool read_key(JNIEnv * env, jbyteArray key, uint8_t out[32]) {
    if (!key) return false;
    if (env->GetArrayLength(key) != 32) return false;
    env->GetByteArrayRegion(key, 0, 32, reinterpret_cast<jbyte *>(out));
    return true;
}
} // namespace

JNI_FN(jlong, indexCreate)(JNIEnv * env, jclass, jlong embedder, jint chunk, jint overlap) {
    brw_index_params p{chunk, overlap};
    brw_index * idx = nullptr;
    if (throw_if_error(env, brw_index_create(M(embedder), &p, &idx))) return 0;
    return reinterpret_cast<jlong>(idx);
}

JNI_FN(jlong, indexLoad)(JNIEnv * env, jclass, jlong embedder, jstring path, jbyteArray key) {
    uint8_t k[32];
    const bool has_key = read_key(env, key, k);
    if (key && !has_key) { throw_if_error(env, BRW_ERR_INVALID_ARG); return 0; }
    brw_index * idx = nullptr;
    const brw_status st = brw_index_load(M(embedder), to_utf8(env, path).c_str(), has_key ? k : nullptr, &idx);
    brw_secure_zero(k, sizeof k);
    if (throw_if_error(env, st)) return 0;
    return reinterpret_cast<jlong>(idx);
}

JNI_FN(void, indexFree)(JNIEnv *, jclass, jlong idx) { brw_index_free(I(idx)); }
JNI_FN(jint, indexCount)(JNIEnv *, jclass, jlong idx) { return brw_index_count(I(idx)); }

JNI_FN(jint, indexAdd)(JNIEnv * env, jclass, jlong idx, jstring id, jstring text) {
    int32_t n = 0;
    throw_if_error(env, brw_index_add(I(idx), to_utf8(env, id).c_str(), to_utf8(env, text).c_str(), &n));
    return n;
}

JNI_FN(jint, indexRemove)(JNIEnv * env, jclass, jlong idx, jstring id) {
    int32_t n = 0;
    throw_if_error(env, brw_index_remove(I(idx), to_utf8(env, id).c_str(), &n));
    return n;
}

JNI_FN(jobjectArray, indexSearch)(JNIEnv * env, jclass, jlong idx, jstring query, jint top_k) {
    brw_search_hit * hits = nullptr;
    int32_t n = 0;
    if (throw_if_error(env, brw_index_search(I(idx), to_utf8(env, query).c_str(), top_k, &hits, &n))) return nullptr;
    return make_hits(env, hits, n);
}

JNI_FN(jobject, indexAsk)(JNIEnv * env, jclass, jlong llm, jlong idx, jstring question, jint top_k) {
    char * ans = nullptr;
    brw_search_hit * src = nullptr;
    int32_t n = 0;
    if (throw_if_error(env, brw_ask(M(llm), I(idx), to_utf8(env, question).c_str(), top_k, &ans, &src, &n))) return nullptr;
    jstring text = take_string(env, ans);
    jobjectArray hits = make_hits(env, src, n);
    jclass cls = env->FindClass("io/github/anjananoup/burrowlm/Answer");
    jmethodID ctor = env->GetMethodID(cls, "<init>", "(Ljava/lang/String;[Lio/github/anjananoup/burrowlm/SearchHit;)V");
    return env->NewObject(cls, ctor, text, hits);
}

JNI_FN(void, indexSave)(JNIEnv * env, jclass, jlong idx, jstring path, jbyteArray key) {
    uint8_t k[32];
    const bool has_key = read_key(env, key, k);
    if (key && !has_key) { throw_if_error(env, BRW_ERR_INVALID_ARG); return; }
    const brw_status st = brw_index_save(I(idx), to_utf8(env, path).c_str(), has_key ? k : nullptr);
    brw_secure_zero(k, sizeof k);
    throw_if_error(env, st);
}
