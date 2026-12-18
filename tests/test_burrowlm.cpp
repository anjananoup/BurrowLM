// Unit tests (no model needed) + integration tests when BRW_TEST_MODEL points
// to a small instruct GGUF, e.g. Qwen2.5-0.5B-Instruct Q4_K_M.

#include "internal.hpp"
#include "burrowlm/burrowlm.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

static int g_failed = 0, g_passed = 0;
#define CHECK(cond) do { if (cond) { ++g_passed; } else { ++g_failed; \
    fprintf(stderr, "FAIL %s:%d: %s  (last error: %s)\n", __FILE__, __LINE__, #cond, brw_last_error()); } } while (0)

static std::string tmp_path(const char * name) {
    return (std::filesystem::temp_directory_path() / name).string();
}

static void write_file(const std::string & p, const std::string & data) {
    std::ofstream f(p, std::ios::binary);
    f.write(data.data(), std::streamsize(data.size()));
}

static std::string read_file(const std::string & p) {
    std::ifstream f(p, std::ios::binary);
    return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

static void test_unit() {
    // utf8
    CHECK(burrowlm::utf8_incomplete_tail("abc") == 0);
    CHECK(burrowlm::utf8_incomplete_tail("a\xC3") == 1);          // first byte of 2-byte char
    CHECK(burrowlm::utf8_incomplete_tail("a\xC3\xA9") == 0);      // é complete
    CHECK(burrowlm::utf8_incomplete_tail("\xF0\x9F\x98") == 3);   // 3 of 4 bytes of emoji
    CHECK(burrowlm::utf8_incomplete_tail("\xF0\x9F\x98\x80") == 0);

    // grammar builders
    CHECK(burrowlm::grammar_choice({"a", "b\"c"}) == "root ::= \"a\" | \"b\\\"c\"\n");
    const std::string g = burrowlm::grammar_json_object({"name"});
    CHECK(g.find("root ::= \"{\" ws \"\\\"name\\\"\" ws \":\" ws value \"}\" ws") == 0);

    // key generation
    uint8_t k1[32], k2[32];
    CHECK(brw_generate_key(k1) == BRW_OK);
    CHECK(brw_generate_key(k2) == BRW_OK);
    CHECK(memcmp(k1, k2, 32) != 0);

    // encryption: wrong key and tampering are rejected, right key decrypts
    std::string plain(3 * (1 << 20) + 12345, '\0');
    for (size_t i = 0; i < plain.size(); ++i) plain[i] = char((i * 131) ^ (i >> 7));
    const std::string in = tmp_path("brw_plain.bin"), enc = tmp_path("brw_enc.brwm");
    write_file(in, plain);
    CHECK(brw_encrypt_model_file(in.c_str(), enc.c_str(), k1) == BRW_OK);
    const std::string cipher = read_file(enc);
    CHECK(cipher.size() == 48 + plain.size() + 4 * 16);
    CHECK(cipher.find(plain.substr(1000, 64)) == std::string::npos);

    std::vector<uint8_t> out;
    CHECK(burrowlm::decrypt_file(enc, k1, out) == BRW_OK);
    CHECK(out.size() == plain.size() && memcmp(out.data(), plain.data(), plain.size()) == 0);
    CHECK(burrowlm::decrypt_file(enc, k2, out) == BRW_ERR_DECRYPT);

    std::string tampered = cipher;
    tampered[48 + 2 * (1 << 20) + 5] ^= 1;
    write_file(enc + ".t", tampered);
    CHECK(burrowlm::decrypt_file(enc + ".t", k1, out) == BRW_ERR_DECRYPT);

    std::string truncated = cipher.substr(0, cipher.size() - (12345 + 16));
    write_file(enc + ".t", truncated);
    CHECK(burrowlm::decrypt_file(enc + ".t", k1, out) == BRW_ERR_DECRYPT);

    std::string header_mod = cipher;
    header_mod[20] ^= 1; // plain_size field
    write_file(enc + ".t", header_mod);
    CHECK(burrowlm::decrypt_file(enc + ".t", k1, out) == BRW_ERR_DECRYPT);

    // public API: an encrypted non-GGUF file decrypts but is rejected as a model
    brw_model * m = nullptr;
    CHECK(brw_model_load_encrypted(enc.c_str(), k1, nullptr, &m) == BRW_ERR_MODEL_LOAD && m == nullptr);
    CHECK(brw_model_load_encrypted(enc.c_str(), k2, nullptr, &m) == BRW_ERR_DECRYPT);
    CHECK(brw_model_load("/nonexistent.gguf", nullptr, &m) == BRW_ERR_IO);
    CHECK(brw_model_load(in.c_str(), nullptr, &m) == BRW_ERR_MODEL_LOAD);

    remove(in.c_str()); remove(enc.c_str()); remove((enc + ".t").c_str());

    brw_device_info d;
    CHECK(brw_get_device_info(&d) == BRW_OK && d.ram_total_bytes > 0);

    // chunker
    {
        std::string doc;
        for (int i = 0; i < 40; ++i) doc += "Sentence number " + std::to_string(i) + " talks about topic " + std::to_string(i % 5) + ". ";
        auto chunks = burrowlm::chunk_text(doc, 200, 40);
        CHECK(chunks.size() > 5);
        bool sizes_ok = true;
        for (auto & c : chunks) if (c.size() > 200 + 40 + 2 || c.empty()) sizes_ok = false;
        CHECK(sizes_ok);
        CHECK(chunks.front().rfind("Sentence number 0", 0) == 0);
        CHECK(chunks.back().find("Sentence number 39") != std::string::npos);
        // a single huge word must still be split, without breaking UTF-8
        std::string big;
        for (int i = 0; i < 300; ++i) big += "\xC3\xA9"; // é x300 = 600 bytes
        auto parts = burrowlm::chunk_text(big, 100, 0);
        bool utf8_ok = parts.size() >= 6;
        for (auto & p : parts) if (burrowlm::utf8_incomplete_tail(p) != 0 || (unsigned char) p[0] == 0xA9) utf8_ok = false;
        CHECK(utf8_ok);
        CHECK(burrowlm::chunk_text("   \n\n  ", 100, 10).empty());
        CHECK(burrowlm::chunk_text("short text", 800, 120).size() == 1);
    }
}

struct Collect { std::string text; int calls = 0; };
static bool collect(const char * piece, void * ud) {
    auto * c = static_cast<Collect *>(ud);
    c->text += piece;
    c->calls++;
    return true;
}


static void test_index(brw_model * embedder, brw_model * llm, const char * label) {
    printf("  index (%s)\n", label);
    brw_index * idx = nullptr;
    CHECK(brw_index_create(embedder, nullptr, &idx) == BRW_OK);
    if (!idx) return;
    int32_t n = 0;
    CHECK(brw_index_add(idx, "hr-policy", "Employees get 24 days of paid vacation per year. Unused vacation days can be "
                        "carried over until March 31 of the following year. Sick leave is unlimited with a doctor's note.", &n) == BRW_OK && n >= 1);
    CHECK(brw_index_add(idx, "it-guide", "To reset your laptop password, open the self-service portal and choose Forgot password. "
                        "The VPN client must be updated every quarter. Printers are on the second floor.", &n) == BRW_OK);
    CHECK(brw_index_add(idx, "cafeteria", "The cafeteria serves lunch from 12:00 to 14:00. Vegetarian and vegan options are "
                        "available every day. Coffee is free for all staff.", &n) == BRW_OK);
    const int32_t total = brw_index_count(idx);
    CHECK(total >= 3);

    brw_search_hit * hits = nullptr;
    int32_t nh = 0;
    CHECK(brw_index_search(idx, "How many vacation days do I get?", 2, &hits, &nh) == BRW_OK && nh == 2);
    CHECK(nh > 0 && strcmp(hits[0].doc_id, "hr-policy") == 0 && hits[0].score >= hits[1].score);
    if (nh > 0) printf("    search top: %s (%.3f)\n", hits[0].doc_id, hits[0].score);
    brw_search_hits_free(hits, nh);

    CHECK(brw_index_search(idx, "how do I change my password", 1, &hits, &nh) == BRW_OK && nh == 1);
    CHECK(nh == 1 && strcmp(hits[0].doc_id, "it-guide") == 0);
    brw_search_hits_free(hits, nh);

    char * ans = nullptr;
    brw_search_hit * src = nullptr;
    int32_t nsrc = 0;
    CHECK(brw_ask(llm, idx, "Until when can unused vacation days be carried over?", 2, &ans, &src, &nsrc) == BRW_OK);
    CHECK(ans && strstr(ans, "March"));
    CHECK(nsrc == 2 && strcmp(src[0].doc_id, "hr-policy") == 0);
    printf("    ask: %s\n", ans ? ans : "");
    brw_string_free(ans);
    brw_search_hits_free(src, nsrc);

    // replace + remove
    CHECK(brw_index_add(idx, "cafeteria", "The cafeteria is closed for renovation.", &n) == BRW_OK && n == 1);
    int32_t removed = 0;
    CHECK(brw_index_remove(idx, "it-guide", &removed) == BRW_OK && removed >= 1);

    // encrypted save / load, wrong key, plain save / load
    uint8_t key[32], bad[32];
    brw_generate_key(key);
    brw_generate_key(bad);
    const std::string p_enc = tmp_path("brw_index.brwm"), p_plain = tmp_path("brw_index.bin");
    CHECK(brw_index_save(idx, p_enc.c_str(), key) == BRW_OK);
    CHECK(read_file(p_enc).find("renovation") == std::string::npos);
    CHECK(brw_index_save(idx, p_plain.c_str(), nullptr) == BRW_OK);
    brw_index * loaded = nullptr;
    CHECK(brw_index_load(embedder, p_enc.c_str(), bad, &loaded) == BRW_ERR_DECRYPT);
    CHECK(brw_index_load(embedder, p_enc.c_str(), nullptr, &loaded) == BRW_ERR_DECRYPT);
    CHECK(brw_index_load(embedder, p_enc.c_str(), key, &loaded) == BRW_OK && loaded);
    if (loaded) {
        CHECK(brw_index_count(loaded) == brw_index_count(idx));
        CHECK(brw_index_search(loaded, "Is the cafeteria open for lunch?", 1, &hits, &nh) == BRW_OK && nh == 1 && strcmp(hits[0].doc_id, "cafeteria") == 0);
        brw_search_hits_free(hits, nh);
        brw_index_free(loaded);
    }
    CHECK(brw_index_load(embedder, p_plain.c_str(), nullptr, &loaded) == BRW_OK && loaded);
    brw_index_free(loaded);
    if (embedder != llm) {
        // vectors from another model are incompatible: refuse
        CHECK(brw_index_load(llm, p_plain.c_str(), nullptr, &loaded) == BRW_ERR_INVALID_ARG);
    }
    remove(p_enc.c_str());
    remove(p_plain.c_str());
    brw_index_free(idx);
}

static void test_model(const char * path) {
    printf("integration tests with %s\n", path);
    brw_model * m = nullptr;
    CHECK(brw_model_load(path, nullptr, &m) == BRW_OK);
    if (!m) return;

    brw_model_info info;
    CHECK(brw_model_get_info(m, &info) == BRW_OK && info.n_layers > 0 && info.n_ctx > 0);
    printf("  model %s, %d layers, ctx %d, gpu layers %d\n", info.name, info.n_layers, info.n_ctx, info.n_gpu_layers);

    // streaming completion
    Collect c;
    brw_gen_params gp = brw_gen_default_params();
    gp.max_tokens = 16;
    gp.temperature = 0;
    char * text = nullptr;
    CHECK(brw_complete(m, "The capital of France is", &gp, collect, &c, &text) == BRW_OK);
    CHECK(text && c.text == text && c.calls > 0);
    printf("  complete: %s\n", text ? text : "");
    brw_string_free(text);

    // classify
    const char * labels[] = {"positive", "negative", "neutral"};
    int32_t idx = -1;
    CHECK(brw_classify(m, "I absolutely love this phone, the battery lasts forever!", labels, 3, &idx) == BRW_OK);
    CHECK(idx == 0);
    printf("  classify: %s\n", idx >= 0 ? labels[idx] : "?");

    // extract JSON (grammar guarantees the key order/shape)
    const char * fields[] = {"name", "age", "city"};
    char * json = nullptr;
    CHECK(brw_extract_json(m, "Maria is 34 years old and lives in Lisbon.", fields, 3, nullptr, &json) == BRW_OK);
    CHECK(json && json[0] == '{' && strstr(json, "\"name\"") && strstr(json, "\"city\""));
    printf("  extract: %s\n", json ? json : "");
    brw_string_free(json);

    // summarize
    char * sum = nullptr;
    CHECK(brw_summarize(m, "The meeting covered the Q3 budget. Marketing spend rises 10%. Hiring is frozen until "
                           "January. The new office opens in March.", 20, &sum) == BRW_OK);
    CHECK(sum && strlen(sum) > 0);
    printf("  summarize: %s\n", sum ? sum : "");
    brw_string_free(sum);

    // answer
    char * ans = nullptr;
    CHECK(brw_answer(m, "When does the new office open?", "The new office opens in March 2027.", &ans) == BRW_OK);
    CHECK(ans && strstr(ans, "March"));
    printf("  answer: %s\n", ans ? ans : "");
    brw_string_free(ans);

    // chat keeps context across turns
    brw_session * s = nullptr;
    CHECK(brw_session_create(m, "You are a helpful assistant. Keep answers short.", &s) == BRW_OK);
    char * r1 = nullptr, * r2 = nullptr;
    gp.max_tokens = 48;
    CHECK(brw_session_chat(s, "My name is Arun. Please remember it.", &gp, nullptr, nullptr, &r1) == BRW_OK);
    CHECK(brw_session_chat(s, "What is my name?", &gp, nullptr, nullptr, &r2) == BRW_OK);
    CHECK(r2 && strstr(r2, "Arun"));
    printf("  chat: %s | %s\n", r1 ? r1 : "", r2 ? r2 : "");
    brw_string_free(r1); brw_string_free(r2);
    brw_session_free(s);

    // embeddings: similar sentences score higher
    int32_t dim = 0;
    CHECK(brw_embed(m, "x", nullptr, 0, &dim) == BRW_OK && dim > 0);
    const size_t n = static_cast<size_t>(dim);
    std::vector<float> a(n), b(n), cvec(n);
    CHECK(brw_embed(m, "The cat sits on the mat.", a.data(), dim, &dim) == BRW_OK);
    CHECK(brw_embed(m, "A kitten is resting on the rug.", b.data(), dim, &dim) == BRW_OK);
    CHECK(brw_embed(m, "Quarterly tax filing deadlines for corporations.", cvec.data(), dim, &dim) == BRW_OK);
    double ab = 0, ac = 0;
    for (int i = 0; i < dim; ++i) { ab += a[size_t(i)] * b[size_t(i)]; ac += a[size_t(i)] * cvec[size_t(i)]; }
    printf("  embed: dim %d, sim(similar)=%.3f sim(unrelated)=%.3f\n", dim, ab, ac);
    CHECK(ab > ac);


    // cancel from inside the streaming callback
    {
        struct Ctx { brw_model * m; int n = 0; } cctx{m};
        auto cancel_cb = [](const char *, void * ud) -> bool {
            auto * c = static_cast<Ctx *>(ud);
            if (++c->n == 3) brw_model_cancel(c->m);
            return true;
        };
        brw_gen_params lp = brw_gen_default_params();
        lp.max_tokens = 200;
        CHECK(brw_complete(m, "Write a long story about a dragon.", &lp, cancel_cb, &cctx, nullptr) == BRW_ERR_CANCELLED);
        // model stays usable after a cancel
        char * after = nullptr;
        lp.max_tokens = 8;
        lp.temperature = 0;
        CHECK(brw_complete(m, "1, 2, 3,", &lp, nullptr, nullptr, &after) == BRW_OK && after);
        brw_string_free(after);
    }

    // document index with the chat model as embedder
    test_index(m, m, "chat model");

    brw_model_free(m);

    // small context: a too-long turn fails cleanly and the session survives
    {
        brw_model_params mp = brw_model_default_params();
        mp.n_ctx = 256;
        brw_model * sm = nullptr;
        CHECK(brw_model_load(path, &mp, &sm) == BRW_OK);
        if (sm) {
            brw_model_info si;
            brw_model_get_info(sm, &si);
            CHECK(si.n_ctx == 256);
            brw_session * ss = nullptr;
            CHECK(brw_session_create(sm, nullptr, &ss) == BRW_OK);
            // one message bigger than the whole context: clean error
            std::string longmsg;
            for (int i = 0; i < 400; ++i) longmsg += "word ";
            CHECK(brw_session_chat(ss, longmsg.c_str(), nullptr, nullptr, nullptr, nullptr) == BRW_ERR_CONTEXT_FULL);
            // many medium turns: oldest turns are dropped automatically
            brw_gen_params sp = brw_gen_default_params();
            sp.max_tokens = 40;
            sp.temperature = 0;
            bool all_ok = true;
            for (int t = 0; t < 8; ++t) {
                std::string msg = "Turn " + std::to_string(t) + ": tell me one short fact about the number " + std::to_string(t * 7) +
                                  ". Here is some padding text to make the message longer than usual for this test.";
                char * r = nullptr;
                if (brw_session_chat(ss, msg.c_str(), &sp, nullptr, nullptr, &r) != BRW_OK || !r) all_ok = false;
                brw_string_free(r);
            }
            CHECK(all_ok);
            brw_session_free(ss);
            brw_model_free(sm);
        }
    }

    // dedicated embedding model (BERT-style, non-causal, model-defined pooling)
    if (const char * ep = getenv("BRW_TEST_EMBED_MODEL")) {
        brw_model * em = nullptr;
        brw_model * llm = nullptr;
        CHECK(brw_model_load(ep, nullptr, &em) == BRW_OK);
        CHECK(brw_model_load(path, nullptr, &llm) == BRW_OK);
        if (em && llm) test_index(em, llm, "embedding model");
        brw_model_free(em);
        brw_model_free(llm);
    }

    // encrypted round trip with the real model
    uint8_t key[32];
    brw_generate_key(key);
    const std::string enc = tmp_path("brw_model.brwm");
    CHECK(brw_encrypt_model_file(path, enc.c_str(), key) == BRW_OK);
    brw_model * em = nullptr;
    CHECK(brw_model_load_encrypted(enc.c_str(), key, nullptr, &em) == BRW_OK);
    if (em) {
        char * t2 = nullptr;
        gp.max_tokens = 16;
        CHECK(brw_complete(em, "The capital of France is", &gp, nullptr, nullptr, &t2) == BRW_OK);
        CHECK(t2 && strstr(t2, "Paris"));
        printf("  encrypted complete: %s\n", t2 ? t2 : "");
        brw_string_free(t2);
        brw_model_free(em);
    }
    remove(enc.c_str());
}

int main() {
    test_unit();
    if (const char * mp = getenv("BRW_TEST_MODEL")) test_model(mp);
    else printf("BRW_TEST_MODEL not set: skipping integration tests\n");
    printf("%d passed, %d failed\n", g_passed, g_failed);
    return g_failed ? 1 : 0;
}
