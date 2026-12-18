/*
 * OnDeviceLLM (odl) - run small open LLMs fully on-device.
 *
 * Plain C API so it can be called from Swift (iOS), Kotlin/JNI (Android),
 * C# P/Invoke (Windows) and any other language with a C FFI.
 *
 * Conventions
 *  - Every fallible call returns odl_status. On failure, odl_last_error()
 *    returns a human-readable message for the calling thread.
 *  - Strings are UTF-8. Strings returned through `char ** out` are owned by
 *    the caller and must be released with odl_string_free().
 *  - An odl_model may be used from several threads; task calls on the same
 *    model are serialized internally. An odl_session must not be used from
 *    two threads at once, except odl_session_cancel() which is always safe.
 */
#ifndef ODL_H
#define ODL_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#  if defined(ODL_BUILD)
#    define ODL_API __declspec(dllexport)
#  elif defined(ODL_SHARED)
#    define ODL_API __declspec(dllimport)
#  else
#    define ODL_API
#  endif
#else
#  define ODL_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* ------------------------------------------------------------------------ */
/* Status codes                                                             */
/* ------------------------------------------------------------------------ */

typedef enum odl_status {
    ODL_OK                 = 0,
    ODL_ERR_INVALID_ARG    = 1,
    ODL_ERR_IO             = 2,  /* file missing / unreadable / unwritable    */
    ODL_ERR_DECRYPT        = 3,  /* wrong key, corrupted or tampered file     */
    ODL_ERR_MODEL_LOAD     = 4,  /* not a valid GGUF model / unsupported arch */
    ODL_ERR_OUT_OF_MEMORY  = 5,  /* model + context do not fit memory budget  */
    ODL_ERR_CONTEXT        = 6,  /* failed to create inference context        */
    ODL_ERR_CONTEXT_FULL   = 7,  /* conversation exceeds context; reset it    */
    ODL_ERR_TOKENIZE       = 8,
    ODL_ERR_DECODE         = 9,
    ODL_ERR_GRAMMAR        = 10, /* invalid GBNF grammar                      */
    ODL_ERR_CANCELLED      = 11,
    ODL_ERR_UNSUPPORTED    = 12,
    ODL_ERR_INTERNAL       = 13
} odl_status;

/* ------------------------------------------------------------------------ */
/* Library                                                                  */
/* ------------------------------------------------------------------------ */

ODL_API const char * odl_version(void);

/* Optional: called automatically by the first model load. */
ODL_API void odl_init(void);
ODL_API void odl_shutdown(void);

/* Message describing the last error on the calling thread ("" if none). */
ODL_API const char * odl_last_error(void);

ODL_API void odl_string_free(char * s);

/* Log verbosity of the underlying engine: 0 = silent (default), 1 = errors,
 * 2 = warnings, 3 = info. */
ODL_API void odl_set_log_level(int32_t level);

/* ------------------------------------------------------------------------ */
/* Device / memory                                                          */
/* ------------------------------------------------------------------------ */

typedef struct odl_device_info {
    int64_t ram_total_bytes;
    int64_t ram_available_bytes;  /* what this process can still use        */
    int32_t gpu_count;            /* GPUs usable by the engine (Metal, CUDA, Vulkan...) */
    int64_t vram_total_bytes;     /* of the best GPU, 0 if none             */
    int64_t vram_free_bytes;
    bool    gpu_unified_memory;   /* GPU shares system RAM (Apple, most phones) */
    char    gpu_name[128];
} odl_device_info;

ODL_API odl_status odl_get_device_info(odl_device_info * out);

/* ------------------------------------------------------------------------ */
/* Model                                                                    */
/* ------------------------------------------------------------------------ */

typedef struct odl_model   odl_model;
typedef struct odl_session odl_session;

typedef enum odl_device_pref {
    ODL_DEVICE_AUTO = 0, /* use the GPU / VRAM when present, else CPU / RAM */
    ODL_DEVICE_CPU  = 1, /* RAM only                                        */
    ODL_DEVICE_GPU  = 2  /* offload as much as possible, fail if no GPU     */
} odl_device_pref;

#define ODL_GPU_LAYERS_AUTO (-2)
#define ODL_GPU_LAYERS_ALL  (-1)

typedef struct odl_model_params {
    odl_device_pref device;
    int32_t n_gpu_layers;        /* ODL_GPU_LAYERS_AUTO (default), _ALL, or N  */
    int32_t n_ctx;               /* context length in tokens; 0 = auto         */
    int32_t n_threads;           /* CPU threads; 0 = auto                      */
    int64_t memory_budget_bytes; /* 0 = auto (80% of available RAM),
                                    -1 = do not check                          */
    bool    use_mmap;            /* map plain model files instead of reading
                                    them (lower peak RAM). Ignored for
                                    encrypted models. Default true.            */
} odl_model_params;

ODL_API odl_model_params odl_model_default_params(void);

/* Load a plain GGUF file. */
ODL_API odl_status odl_model_load(const char * path,
                                  const odl_model_params * params, /* NULL = defaults */
                                  odl_model ** out_model);

/* Load a model encrypted with odl_encrypt_model_file(). It is decrypted into
 * memory only; plaintext weights are never written to disk. Peak RAM during
 * load is about 2x the model size. Keep the key in the platform keystore
 * (iOS Keychain, Android Keystore, Windows DPAPI). */
ODL_API odl_status odl_model_load_encrypted(const char * path,
                                            const uint8_t key[32],
                                            const odl_model_params * params,
                                            odl_model ** out_model);

ODL_API void odl_model_free(odl_model * model);

typedef struct odl_model_info {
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
} odl_model_info;

ODL_API odl_status odl_model_get_info(const odl_model * model, odl_model_info * out);

/* Abort whatever task is running on this model (thread-safe). */
ODL_API void odl_model_cancel(odl_model * model);

/* ------------------------------------------------------------------------ */
/* Generation                                                               */
/* ------------------------------------------------------------------------ */

typedef struct odl_gen_params {
    int32_t     max_tokens;      /* default 512                              */
    float       temperature;     /* default 0.7; <= 0 means greedy           */
    float       top_p;           /* default 0.95                             */
    int32_t     top_k;           /* default 40                               */
    float       min_p;           /* default 0.05                             */
    float       repeat_penalty;  /* default 1.1; 1.0 disables                */
    uint32_t    seed;            /* 0 = random                               */
    const char * grammar;        /* optional GBNF grammar to constrain output */
} odl_gen_params;

ODL_API odl_gen_params odl_gen_default_params(void);

/* Streaming callback: called with each new piece of UTF-8 text (always whole
 * characters). Return false to stop generation early. */
typedef bool (*odl_token_callback)(const char * piece, void * user_data);

/* Raw completion of `prompt` with no chat template. */
ODL_API odl_status odl_complete(odl_model * model,
                                const char * prompt,
                                const odl_gen_params * params, /* NULL = defaults */
                                odl_token_callback on_token,   /* may be NULL     */
                                void * user_data,
                                char ** out_text);             /* may be NULL     */

/* Multi-turn chat. Each session owns its own context (KV cache), so earlier
 * turns are not re-processed. */
ODL_API odl_status odl_session_create(odl_model * model,
                                      const char * system_prompt, /* may be NULL */
                                      odl_session ** out_session);
ODL_API void       odl_session_free(odl_session * session);
ODL_API void       odl_session_reset(odl_session * session);
ODL_API void       odl_session_cancel(odl_session * session);
ODL_API odl_status odl_session_chat(odl_session * session,
                                    const char * user_message,
                                    const odl_gen_params * params,
                                    odl_token_callback on_token,
                                    void * user_data,
                                    char ** out_text);

/* ------------------------------------------------------------------------ */
/* Tasks: one-shot helpers with prompts and output constraints built in     */
/* ------------------------------------------------------------------------ */

/* Summarize text. max_words <= 0 lets the model choose. */
ODL_API odl_status odl_summarize(odl_model * model, const char * text,
                                 int32_t max_words, char ** out_text);

/* Pick exactly one label. Output is constrained by grammar, so the result is
 * always one of `labels`. */
ODL_API odl_status odl_classify(odl_model * model, const char * text,
                                const char * const * labels, size_t n_labels,
                                int32_t * out_index);

/* Extract a JSON object with exactly the given keys (values may be strings,
 * numbers, booleans, null, arrays or objects). With n_fields == 0 any JSON
 * object is allowed. `instruction` is optional extra guidance. Output is
 * grammar-constrained, so it is always valid JSON. */
ODL_API odl_status odl_extract_json(odl_model * model, const char * text,
                                    const char * const * fields, size_t n_fields,
                                    const char * instruction,
                                    char ** out_json);

ODL_API odl_status odl_translate(odl_model * model, const char * text,
                                 const char * target_language, char ** out_text);

/* Answer a question using only the supplied context (e.g. retrieved
 * document chunks). */
ODL_API odl_status odl_answer(odl_model * model, const char * question,
                              const char * context, char ** out_text);

/* Sentence embedding (mean-pooled unless the model defines pooling),
 * L2-normalised. Pass out_vec = NULL to query the dimension in *out_dim. */
ODL_API odl_status odl_embed(odl_model * model, const char * text,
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

typedef struct odl_index odl_index;

typedef struct odl_index_params {
    int32_t chunk_chars;    /* target chunk size in bytes; default 800   */
    int32_t overlap_chars;  /* text repeated between chunks; default 120 */
} odl_index_params;

typedef struct odl_search_hit {
    char *  doc_id;
    char *  text;
    int32_t chunk_index;    /* position of the chunk inside its document */
    float   score;          /* cosine similarity, higher is better       */
} odl_search_hit;

ODL_API odl_index_params odl_index_default_params(void);

ODL_API odl_status odl_index_create(odl_model * embedder, const odl_index_params * params, /* NULL = defaults */
                                    odl_index ** out_index);
ODL_API void       odl_index_free(odl_index * index);

/* Add (or replace, if doc_id already exists) a document. */
ODL_API odl_status odl_index_add(odl_index * index, const char * doc_id, const char * text,
                                 int32_t * out_chunks /* may be NULL */);
ODL_API odl_status odl_index_remove(odl_index * index, const char * doc_id, int32_t * out_removed /* may be NULL */);
ODL_API int32_t    odl_index_count(const odl_index * index); /* number of chunks */

/* Best `top_k` chunks for `query`, highest score first. Free the result with
 * odl_search_hits_free(). */
ODL_API odl_status odl_index_search(odl_index * index, const char * query, int32_t top_k,
                                    odl_search_hit ** out_hits, int32_t * out_count);
ODL_API void       odl_search_hits_free(odl_search_hit * hits, int32_t count);

/* Save / load. With a key the file is encrypted like models (.odlm format);
 * pass NULL for a plain file. Loading checks that the embedder matches the
 * one used to build the index. */
ODL_API odl_status odl_index_save(odl_index * index, const char * path, const uint8_t key[32] /* may be NULL */);
ODL_API odl_status odl_index_load(odl_model * embedder, const char * path, const uint8_t key[32] /* may be NULL */,
                                  odl_index ** out_index);

/* Retrieve the best `top_k` chunks (0 = 4) and answer `question` from them
 * with `llm` (may be the same model as the embedder). The chunks used can be
 * returned through out_sources / out_n_sources (both may be NULL). */
ODL_API odl_status odl_ask(odl_model * llm, odl_index * index, const char * question, int32_t top_k,
                           char ** out_answer,
                           odl_search_hit ** out_sources, int32_t * out_n_sources);

/* ------------------------------------------------------------------------ */
/* Model encryption                                                         */
/* ------------------------------------------------------------------------ */

/* Generate a random 32-byte key from the OS CSPRNG. */
ODL_API odl_status odl_generate_key(uint8_t out_key[32]);

/* Encrypt a GGUF file (XChaCha20-Poly1305, chunked, authenticated). */
ODL_API odl_status odl_encrypt_model_file(const char * in_path,
                                          const char * out_path,
                                          const uint8_t key[32]);

/* Overwrite memory with zeros in a way the compiler will not optimise out. */
ODL_API void odl_secure_zero(void * ptr, size_t size);

#ifdef __cplusplus
}
#endif

#endif /* ODL_H */
