// odl-cli: try the library from a terminal and prepare encrypted models.
//
//   odl-cli device
//   odl-cli keygen                      > model.key       (64 hex chars)
//   odl-cli encrypt in.gguf out.odlm --key-file model.key
//   odl-cli info      -m model.gguf [--key-file k]
//   odl-cli chat      -m model.gguf [--system "..."]
//   odl-cli complete  -m model.gguf "prompt"
//   odl-cli summarize -m model.gguf "text"
//   odl-cli classify  -m model.gguf "text" label1 label2 ...
//   odl-cli extract   -m model.gguf "text" field1 field2 ...
//   odl-cli translate -m model.gguf "text" French
//   odl-cli answer    -m model.gguf "question" "context"
//   odl-cli embed     -m model.gguf "text"
//   odl-cli ask       -m model.gguf [--embed embedder.gguf] "question" doc1.txt doc2.md ...
// Common options: --cpu  --ctx N  --verbose

#include "odl/odl.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

static int die(const char * what) {
    fprintf(stderr, "error: %s: %s\n", what, odl_last_error());
    return 1;
}

static bool parse_hex_key(const std::string & hex, uint8_t key[32]) {
    std::string h;
    for (char c : hex) if (!isspace((unsigned char) c)) h += c;
    if (h.size() != 64) return false;
    for (int i = 0; i < 32; ++i) {
        unsigned v;
        if (sscanf(h.c_str() + 2 * i, "%2x", &v) != 1) return false;
        key[i] = uint8_t(v);
    }
    return true;
}

static bool read_key_file(const std::string & path, uint8_t key[32]) {
    std::ifstream f(path);
    std::string s((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    return parse_hex_key(s, key);
}

static bool print_piece(const char * piece, void *) {
    fputs(piece, stdout);
    fflush(stdout);
    return true;
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <device|keygen|encrypt|info|chat|complete|summarize|classify|extract|translate|answer|embed|ask> ...\n", argv[0]);
        return 2;
    }
    const std::string cmd = argv[1];
    std::string model_path, key_file, system_prompt, embed_path;
    std::vector<std::string> pos;
    odl_model_params mp = odl_model_default_params();
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "-m" && i + 1 < argc) model_path = argv[++i];
        else if (a == "--key-file" && i + 1 < argc) key_file = argv[++i];
        else if (a == "--system" && i + 1 < argc) system_prompt = argv[++i];
        else if (a == "--embed" && i + 1 < argc) embed_path = argv[++i];
        else if (a == "--ctx" && i + 1 < argc) mp.n_ctx = atoi(argv[++i]);
        else if (a == "--cpu") mp.device = ODL_DEVICE_CPU;
        else if (a == "--verbose") odl_set_log_level(3);
        else pos.push_back(a);
    }

    if (cmd == "device") {
        odl_device_info d;
        if (odl_get_device_info(&d) != ODL_OK) return die("device");
        printf("RAM total      : %lld MB\n", (long long) (d.ram_total_bytes >> 20));
        printf("RAM available  : %lld MB\n", (long long) (d.ram_available_bytes >> 20));
        printf("GPUs           : %d\n", d.gpu_count);
        if (d.gpu_count) {
            printf("GPU            : %s (%s memory)\n", d.gpu_name, d.gpu_unified_memory ? "unified" : "dedicated");
            printf("VRAM free/total: %lld / %lld MB\n", (long long) (d.vram_free_bytes >> 20), (long long) (d.vram_total_bytes >> 20));
        }
        return 0;
    }
    if (cmd == "keygen") {
        uint8_t key[32];
        if (odl_generate_key(key) != ODL_OK) return die("keygen");
        for (uint8_t b : key) printf("%02x", b);
        printf("\n");
        odl_secure_zero(key, sizeof key);
        return 0;
    }
    if (cmd == "encrypt") {
        uint8_t key[32];
        if (pos.size() != 2 || key_file.empty() || !read_key_file(key_file, key)) {
            fprintf(stderr, "usage: odl-cli encrypt in.gguf out.odlm --key-file model.key\n");
            return 2;
        }
        const odl_status st = odl_encrypt_model_file(pos[0].c_str(), pos[1].c_str(), key);
        odl_secure_zero(key, sizeof key);
        if (st != ODL_OK) return die("encrypt");
        printf("encrypted %s -> %s\n", pos[0].c_str(), pos[1].c_str());
        return 0;
    }

    if (model_path.empty()) { fprintf(stderr, "missing -m model\n"); return 2; }
    odl_model * model = nullptr;
    odl_status st;
    if (!key_file.empty()) {
        uint8_t key[32];
        if (!read_key_file(key_file, key)) { fprintf(stderr, "bad key file\n"); return 2; }
        st = odl_model_load_encrypted(model_path.c_str(), key, &mp, &model);
        odl_secure_zero(key, sizeof key);
    } else {
        st = odl_model_load(model_path.c_str(), &mp, &model);
    }
    if (st != ODL_OK) return die("load");

    auto need = [&](size_t n, const char * usage) {
        if (pos.size() < n) { fprintf(stderr, "usage: odl-cli %s\n", usage); exit(2); }
    };
    char * out = nullptr;
    int rc = 0;

    if (cmd == "info") {
        odl_model_info info;
        odl_model_get_info(model, &info);
        printf("name         : %s\narchitecture : %s\nparameters   : %.2f B\nsize         : %lld MB\n"
               "layers       : %d (%d on GPU)\ncontext      : %d (trained %d)\nembedding dim: %d\nchat template: %s\n",
               info.name, info.architecture, info.n_params / 1e9, (long long) (info.size_bytes >> 20),
               info.n_layers, info.n_gpu_layers, info.n_ctx, info.n_ctx_train, info.n_embd,
               info.has_chat_template ? "yes" : "no (using chatml)");
    } else if (cmd == "chat") {
        odl_session * s = nullptr;
        if (odl_session_create(model, system_prompt.empty() ? nullptr : system_prompt.c_str(), &s) != ODL_OK) return die("session");
        std::string line;
        printf("> ");
        while (std::getline(std::cin, line)) {
            if (line == "/reset") { odl_session_reset(s); printf("(reset)\n> "); continue; }
            if (odl_session_chat(s, line.c_str(), nullptr, print_piece, nullptr, nullptr) != ODL_OK) die("chat");
            printf("\n> ");
        }
        odl_session_free(s);
    } else if (cmd == "complete") {
        need(1, "complete -m model \"prompt\"");
        if (odl_complete(model, pos[0].c_str(), nullptr, print_piece, nullptr, nullptr) != ODL_OK) rc = die("complete");
        printf("\n");
    } else if (cmd == "summarize") {
        need(1, "summarize -m model \"text\"");
        if (odl_summarize(model, pos[0].c_str(), 0, &out) != ODL_OK) rc = die("summarize"); else printf("%s\n", out);
    } else if (cmd == "classify") {
        need(3, "classify -m model \"text\" label1 label2 ...");
        std::vector<const char *> labels;
        for (size_t i = 1; i < pos.size(); ++i) labels.push_back(pos[i].c_str());
        int32_t idx = -1;
        if (odl_classify(model, pos[0].c_str(), labels.data(), labels.size(), &idx) != ODL_OK) rc = die("classify");
        else printf("%s\n", labels[idx]);
    } else if (cmd == "extract") {
        need(1, "extract -m model \"text\" field1 field2 ...");
        std::vector<const char *> fields;
        for (size_t i = 1; i < pos.size(); ++i) fields.push_back(pos[i].c_str());
        if (odl_extract_json(model, pos[0].c_str(), fields.data(), fields.size(), nullptr, &out) != ODL_OK) rc = die("extract");
        else printf("%s\n", out);
    } else if (cmd == "translate") {
        need(2, "translate -m model \"text\" Language");
        if (odl_translate(model, pos[0].c_str(), pos[1].c_str(), &out) != ODL_OK) rc = die("translate"); else printf("%s\n", out);
    } else if (cmd == "answer") {
        need(2, "answer -m model \"question\" \"context\"");
        if (odl_answer(model, pos[0].c_str(), pos[1].c_str(), &out) != ODL_OK) rc = die("answer"); else printf("%s\n", out);
    } else if (cmd == "embed") {
        need(1, "embed -m model \"text\"");
        int32_t dim = 0;
        odl_embed(model, pos[0].c_str(), nullptr, 0, &dim);
        std::vector<float> v(static_cast<size_t>(dim));
        if (odl_embed(model, pos[0].c_str(), v.data(), dim, &dim) != ODL_OK) rc = die("embed");
        else {
            printf("dim=%d [", dim);
            for (int i = 0; i < std::min(dim, 8); ++i) printf("%s%.4f", i ? ", " : "", v[size_t(i)]);
            printf(", ...]\n");
        }
    } else if (cmd == "ask") {
        need(2, "ask -m model [--embed embedder.gguf] \"question\" file1 [file2 ...]");
        odl_model * emb = model;
        if (!embed_path.empty() && odl_model_load(embed_path.c_str(), &mp, &emb) != ODL_OK) return die("load embedder");
        odl_index * idx = nullptr;
        if (odl_index_create(emb, nullptr, &idx) != ODL_OK) return die("index");
        for (size_t i = 1; i < pos.size(); ++i) {
            std::ifstream f(pos[i], std::ios::binary);
            if (!f) { fprintf(stderr, "cannot read %s\n", pos[i].c_str()); continue; }
            std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
            int32_t n = 0;
            if (odl_index_add(idx, pos[i].c_str(), text.c_str(), &n) != ODL_OK) return die("index add");
            fprintf(stderr, "indexed %s (%d chunks)\n", pos[i].c_str(), n);
        }
        odl_search_hit * src = nullptr;
        int32_t nsrc = 0;
        if (odl_ask(model, idx, pos[0].c_str(), 4, &out, &src, &nsrc) != ODL_OK) rc = die("ask");
        else {
            printf("%s\n\nsources:\n", out);
            for (int32_t i = 0; i < nsrc; ++i) printf("  %.3f  %s #%d\n", src[i].score, src[i].doc_id, src[i].chunk_index);
        }
        odl_search_hits_free(src, nsrc);
        odl_index_free(idx);
        if (emb != model) odl_model_free(emb);
    } else {
        fprintf(stderr, "unknown command: %s\n", cmd.c_str());
        rc = 2;
    }
    odl_string_free(out);
    odl_model_free(model);
    return rc;
}
