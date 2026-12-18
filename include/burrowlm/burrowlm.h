/*
 * BurrowLM (burrowlm) - run small open LLMs fully on-device.
 *
 * Plain C API so it can be called from Swift (iOS), Kotlin/JNI (Android),
 * C# P/Invoke (Windows) and any other language with a C FFI.
 *
 * Conventions
 *  - Every fallible call returns brw_status. On failure, brw_last_error()
 *    returns a human-readable message for the calling thread.
 *  - Strings are UTF-8. Strings returned through `char ** out` are owned by
 *    the caller and must be released with brw_string_free().
 *  - An brw_model may be used from several threads; task calls on the same
 *    model are serialized internally. An brw_session must not be used from
 *    two threads at once, except brw_session_cancel() which is always safe.
 */
#ifndef BRW_H
#define BRW_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#  if defined(BRW_BUILD)
#    define BRW_API __declspec(dllexport)
#  elif defined(BRW_SHARED)
#    define BRW_API __declspec(dllimport)
#  else
#    define BRW_API
#  endif
#else
#  define BRW_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* ------------------------------------------------------------------------ */
/* Status codes                                                             */
/* ------------------------------------------------------------------------ */

typedef enum brw_status {
    BRW_OK                 = 0,
    BRW_ERR_INVALID_ARG    = 1,
    BRW_ERR_IO             = 2,  /* file missing / unreadable / unwritable    */
    BRW_ERR_DECRYPT        = 3,  /* wrong key, corrupted or tampered file     */
    BRW_ERR_MODEL_LOAD     = 4,  /* not a valid GGUF model / unsupported arch */
    BRW_ERR_OUT_OF_MEMORY  = 5,  /* model + context do not fit memory budget  */
    BRW_ERR_CONTEXT        = 6,  /* failed to create inference context        */
    BRW_ERR_CONTEXT_FULL   = 7,  /* conversation exceeds context; reset it    */
    BRW_ERR_TOKENIZE       = 8,
    BRW_ERR_DECODE         = 9,
    BRW_ERR_GRAMMAR        = 10, /* invalid GBNF grammar                      */
    BRW_ERR_CANCELLED      = 11,
    BRW_ERR_UNSUPPORTED    = 12,
    BRW_ERR_INTERNAL       = 13
} brw_status;

/* ------------------------------------------------------------------------ */
/* Library                                                                  */
/* ------------------------------------------------------------------------ */

BRW_API const char * brw_version(void);

/* Optional: called automatically by the first model load. */
BRW_API void brw_init(void);
BRW_API void brw_shutdown(void);

/* Message describing the last error on the calling thread ("" if none). */
BRW_API const char * brw_last_error(void);

BRW_API void brw_string_free(char * s);

/* Log verbosity of the underlying engine: 0 = silent (default), 1 = errors,
 * 2 = warnings, 3 = info. */
BRW_API void brw_set_log_level(int32_t level);

/* ------------------------------------------------------------------------ */
/* Device / memory                                                          */
/* ------------------------------------------------------------------------ */

typedef struct brw_device_info {
    int64_t ram_total_bytes;
    int64_t ram_available_bytes;  /* what this process can still use        */
    int32_t gpu_count;            /* GPUs usable by the engine (Metal, CUDA, Vulkan...) */
    int64_t vram_total_bytes;     /* of the best GPU, 0 if none             */
    int64_t vram_free_bytes;
    bool    gpu_unified_memory;   /* GPU shares system RAM (Apple, most phones) */
    char    gpu_name[128];
} brw_device_info;

BRW_API brw_status brw_get_device_info(brw_device_info * out);

/* ------------------------------------------------------------------------ */
/* Model                                                                    */
/* ------------------------------------------------------------------------ */

typedef struct brw_model   brw_model;
typedef struct brw_session brw_session;

typedef enum brw_device_pref {
    BRW_DEVICE_AUTO = 0, /* use the GPU / VRAM when present, else CPU / RAM */
    BRW_DEVICE_CPU  = 1, /* RAM only                                        */
    BRW_DEVICE_GPU  = 2  /* offload as much as possible, fail if no GPU     */
} brw_device_pref;

#define BRW_GPU_LAYERS_AUTO (-2)
#define BRW_GPU_LAYERS_ALL  (-1)

typedef struct brw_model_params {
    brw_device_pref device;
    int32_t n_gpu_layers;        /* BRW_GPU_LAYERS_AUTO (default), _ALL, or N  */
    int32_t n_ctx;               /* context length in tokens; 0 = auto         */
    int32_t n_threads;           /* CPU threads; 0 = auto                      */
    int64_t memory_budget_bytes; /* 0 = auto (80% of available RAM),
                                    -1 = do not check                          */
    bool    use_mmap;            /* map plain model files instead of reading
                                    them (lower peak RAM). Ignored for
                                    encrypted models. Default true.            */
} brw_model_params;

BRW_API brw_model_params brw_model_default_params(void);

/* Load a plain GGUF file. */
BRW_API brw_status brw_model_load(const char * path,
                                  const brw_model_params * params, /* NULL = defaults */
                                  brw_model ** out_model);

/* Load a model encrypted with brw_encrypt_model_file(). It is decrypted into
 * memory only; plaintext weights are never written to disk. Peak RAM during
 * load is about 2x the model size. Keep the key in the platform keystore
 * (iOS Keychain, Android Keystore, Windows DPAPI). */
BRW_API brw_status brw_model_load_encrypted(const char * path,
                                            const uint8_t key[32],
                                            const brw_model_params * params,
                                            brw_model ** out_model);

BRW_API void brw_model_free(brw_model * model);

typedef struct brw_model_info {
    char    architecture[64];
    char    name[128];
    int64_t n_params;
    int64_t size_bytes;
    int32_t n_layers;
    int32_t n_gpu_layers;   /* layers actually placed on the GPU          */
    int32_t n_ctx;          /* context length in use                      */
    int32_t n_ctx_train;
    int32_t n_embd;
    bool    has_chat_template;
} brw_model_info;

BRW_API brw_status brw_model_get_info(const brw_model * model, brw_model_info * out);

/* Abort whatever task is running on this model (thread-safe). */
BRW_API void brw_model_cancel(brw_model * model);

/* ------------------------------------------------------------------------ */
/* Generation                                                               */
/* ------------------------------------------------------------------------ */

typedef struct brw_gen_params {
    int32_t     max_tokens;      /* default 512                              */
    float       temperature;     /* default 0.7; <= 0 means greedy           */
    float       top_p;           /* default 0.95                             */
    int32_t     top_k;           /* default 40                               */
    float       min_p;           /* default 0.05                             */
    float       repeat_penalty;  /* default 1.1; 1.0 disables                */
    uint32_t    seed;            /* 0 = random                               */
    const char * grammar;        /* optional GBNF grammar to constrain output */
} brw_gen_params;

BRW_API brw_gen_params brw_gen_default_params(void);

/* Streaming callback: called with each new piece of UTF-8 text (always whole
 * characters). Return false to stop generation early. */
typedef bool (*brw_token_callback)(const char * piece, void * user_data);

/* Raw completion of `prompt` with no chat template. */
BRW_API brw_status brw_complete(brw_model * model,
                                const char * prompt,
                                const brw_gen_params * params, /* NULL = defaults */
                                brw_token_callback on_token,   /* may be NULL     */
                                void * user_data,
                                char ** out_text);             /* may be NULL     */

/* Multi-turn chat. Each session owns its own context (KV cache), so earlier
 * turns are not re-processed. */
BRW_API brw_status brw_session_create(brw_model * model,
                                      const char * system_prompt, /* may be NULL */
                                      brw_session ** out_session);
BRW_API void       brw_session_free(brw_session * session);
BRW_API void       brw_session_reset(brw_session * session);
BRW_API void       brw_session_cancel(brw_session * session);
BRW_API brw_status brw_session_chat(brw_session * session,
                                    const char * user_message,
                                    const brw_gen_params * params,
                                    brw_token_callback on_token,
                                    void * user_data,
                                    char ** out_text);

/* ------------------------------------------------------------------------ */
/* Tasks: one-shot helpers with prompts and output constraints built in     */
/* ------------------------------------------------------------------------ */

/* Summarize text. max_words <= 0 lets the model choose. */
BRW_API brw_status brw_summarize(brw_model * model, const char * text,
                                 int32_t max_words, char ** out_text);

/* Pick exactly one label. Output is constrained by grammar, so the result is
 * always one of `labels`. */
BRW_API brw_status brw_classify(brw_model * model, const char * text,
                                const char * const * labels, size_t n_labels,
                                int32_t * out_index);

/* Extract a JSON object with exactly the given keys (values may be strings,
 * numbers, booleans, null, arrays or objects). With n_fields == 0 any JSON
 * object is allowed. `instruction` is optional extra guidance. Output is
 * grammar-constrained, so it is always valid JSON. */
BRW_API brw_status brw_extract_json(brw_model * model, const char * text,
                                    const char * const * fields, size_t n_fields,
                                    const char * instruction,
                                    char ** out_json);

BRW_API brw_status brw_translate(brw_model * model, const char * text,
                                 const char * target_language, char ** out_text);

/* Answer a question using only the supplied context (e.g. retrieved
 * document chunks). */
BRW_API brw_status brw_answer(brw_model * model, const char * question,
                              const char * context, char ** out_text);

/* Sentence embedding (mean-pooled unless the model defines pooling),
 * L2-normalised. Pass out_vec = NULL to query the dimension in *out_dim. */
BRW_API brw_status brw_embed(brw_model * model, const char * text,
                             float * out_vec, int32_t capacity, int32_t * out_dim);

/* ------------------------------------------------------------------------ */
/* Local document index (retrieval-augmented generation)                    */
/* ------------------------------------------------------------------------ */
/*
 * Split documents into chunks, embed them with an embedding model (a
 * dedicated one such as bge-small / nomic-embed, or the chat model itself),
 * search by meaning and answer questions from the best chunks. Everything
 * stays on the device; the index can be saved encrypted.
 *
 * The embedder model must stay loaded while the index is used. An index is
 * thread-safe.
 */

typedef struct brw_index brw_index;

typedef struct brw_index_params {
    int32_t chunk_chars;    /* target chunk size in bytes; default 800   */
    int32_t overlap_chars;  /* text repeated between chunks; default 120 */
} brw_index_params;

typedef struct brw_search_hit {
    char *  doc_id;
    char *  text;
    int32_t chunk_index;    /* position of the chunk inside its document */
    float   score;          /* cosine similarity, higher is better       */
} brw_search_hit;

BRW_API brw_index_params brw_index_default_params(void);

BRW_API brw_status brw_index_create(brw_model * embedder, const brw_index_params * params, /* NULL = defaults */
                                    brw_index ** out_index);
BRW_API void       brw_index_free(brw_index * index);

/* Add (or replace, if doc_id already exists) a document. */
BRW_API brw_status brw_index_add(brw_index * index, const char * doc_id, const char * text,
                                 int32_t * out_chunks /* may be NULL */);
BRW_API brw_status brw_index_remove(brw_index * index, const char * doc_id, int32_t * out_removed /* may be NULL */);
BRW_API int32_t    brw_index_count(const brw_index * index); /* number of chunks */

/* Best `top_k` chunks for `query`, highest score first. Free the result with
 * brw_search_hits_free(). */
BRW_API brw_status brw_index_search(brw_index * index, const char * query, int32_t top_k,
                                    brw_search_hit ** out_hits, int32_t * out_count);
BRW_API void       brw_search_hits_free(brw_search_hit * hits, int32_t count);

/* Save / load. With a key the file is encrypted like models (.brwm format);
 * pass NULL for a plain file. Loading checks that the embedder matches the
 * one used to build the index. */
BRW_API brw_status brw_index_save(brw_index * index, const char * path, const uint8_t key[32] /* may be NULL */);
BRW_API brw_status brw_index_load(brw_model * embedder, const char * path, const uint8_t key[32] /* may be NULL */,
                                  brw_index ** out_index);

/* Retrieve the best `top_k` chunks (0 = 4) and answer `question` from them
 * with `llm` (may be the same model as the embedder). The chunks used can be
 * returned through out_sources / out_n_sources (both may be NULL). */
BRW_API brw_status brw_ask(brw_model * llm, brw_index * index, const char * question, int32_t top_k,
                           char ** out_answer,
                           brw_search_hit ** out_sources, int32_t * out_n_sources);

/* ------------------------------------------------------------------------ */
/* Model encryption                                                         */
/* ------------------------------------------------------------------------ */

/* Generate a random 32-byte key from the OS CSPRNG. */
BRW_API brw_status brw_generate_key(uint8_t out_key[32]);

/* Encrypt a GGUF file (XChaCha20-Poly1305, chunked, authenticated). */
BRW_API brw_status brw_encrypt_model_file(const char * in_path,
                                          const char * out_path,
                                          const uint8_t key[32]);

/* Overwrite memory with zeros in a way the compiler will not optimise out. */
BRW_API void brw_secure_zero(void * ptr, size_t size);

#ifdef __cplusplus
}
#endif

#endif /* BRW_H */
