// Local document index: chunking, embedding, brute-force cosine search,
// encrypted persistence and retrieval-augmented answers.

#include "internal.hpp"

#include <algorithm>
#include <cstring>
#include <iterator>
#include <memory>
#include <mutex>

namespace burrowlm {

namespace {

bool is_cont(unsigned char c) { return (c & 0xC0) == 0x80; }

// Largest position <= pos that does not split a UTF-8 sequence.
size_t utf8_floor(const std::string & s, size_t pos) {
    if (pos >= s.size()) return s.size();
    while (pos > 0 && is_cont((unsigned char) s[pos])) --pos;
    return pos;
}

std::string trim_ws(const std::string & s) {
    const char * ws = " \t\r\n";
    const size_t b = s.find_first_not_of(ws);
    if (b == std::string::npos) return {};
    const size_t e = s.find_last_not_of(ws);
    return s.substr(b, e - b + 1);
}

// Split into sentence-like units, keeping their trailing punctuation/spaces.
std::vector<std::string> split_units(const std::string & text) {
    std::vector<std::string> units;
    size_t start = 0;
    for (size_t i = 0; i < text.size(); ++i) {
        const char c = text[i];
        const bool end = c == '\n' ||
            ((c == '.' || c == '!' || c == '?') && i + 1 < text.size() && (text[i + 1] == ' ' || text[i + 1] == '\n'));
        if (!end) continue;
        size_t j = i + 1;
        while (j < text.size() && (text[j] == ' ' || text[j] == '\t')) ++j;
        units.push_back(text.substr(start, j - start));
        start = j;
        i = j - 1;
    }
    if (start < text.size()) units.push_back(text.substr(start));
    return units;
}

// Break a unit longer than `limit` at whitespace, else at a UTF-8 boundary.
void hard_split(const std::string & unit, size_t limit, std::vector<std::string> & out) {
    size_t pos = 0;
    while (unit.size() - pos > limit) {
        size_t cut = utf8_floor(unit, pos + limit);
        const size_t sp = unit.rfind(' ', cut);
        if (sp != std::string::npos && sp > pos + limit / 2) cut = sp + 1;
        if (cut <= pos) cut = pos + limit; // cannot happen with valid UTF-8; be safe
        out.push_back(unit.substr(pos, cut - pos));
        pos = cut;
    }
    if (pos < unit.size()) out.push_back(unit.substr(pos));
}

// Tail of `s` of at most `n` bytes, starting at a word boundary.
std::string overlap_tail(const std::string & s, size_t n) {
    if (n == 0 || s.empty()) return {};
    if (s.size() <= n) return s;
    size_t start = utf8_floor(s, s.size() - n);
    const size_t sp = s.find(' ', start);
    if (sp != std::string::npos && sp + 1 < s.size()) start = sp + 1;
    return s.substr(start);
}

} // namespace

std::vector<std::string> chunk_text(const std::string & text, size_t chunk_chars, size_t overlap_chars) {
    std::vector<std::string> chunks;
    if (chunk_chars < 64) chunk_chars = 64;
    if (overlap_chars >= chunk_chars / 2) overlap_chars = chunk_chars / 4;

    std::vector<std::string> units;
    for (auto & u : split_units(text)) {
        if (u.size() > chunk_chars) hard_split(u, chunk_chars, units);
        else units.push_back(std::move(u));
    }

    std::string cur;
    bool cur_has_new = false; // chunk contains text beyond the overlap
    for (const auto & u : units) {
        if (cur.size() + u.size() > chunk_chars && cur_has_new) {
            std::string done = trim_ws(cur);
            if (!done.empty()) chunks.push_back(done);
            cur = overlap_tail(cur, overlap_chars);
            if (!cur.empty() && cur.back() != ' ' && cur.back() != '\n') cur += ' ';
            cur_has_new = false;
        }
        cur += u;
        if (!trim_ws(u).empty()) cur_has_new = true;
    }
    if (cur_has_new) {
        std::string done = trim_ws(cur);
        if (!done.empty()) chunks.push_back(done);
    }
    return chunks;
}

} // namespace burrowlm

using namespace burrowlm;

// ============================================================================
// index
// ============================================================================

namespace {

struct Chunk {
    std::string        doc_id;
    int32_t            index = 0;
    std::string        text;
    std::vector<float> vec;
};

constexpr char     kIndexMagic[4] = {'B', 'R', 'W', 'I'};
constexpr uint32_t kIndexVersion  = 1;

std::string embedder_name(brw_model * m) {
    brw_model_info info;
    brw_model_get_info(m, &info);
    return std::string(info.architecture) + ":" + info.name;
}

// --- tiny binary writer/reader (little endian, which all targets are) --------
void put32(std::vector<uint8_t> & b, uint32_t v) { for (int i = 0; i < 4; ++i) b.push_back(uint8_t(v >> (8 * i))); }
void put64(std::vector<uint8_t> & b, uint64_t v) { for (int i = 0; i < 8; ++i) b.push_back(uint8_t(v >> (8 * i))); }
void put_str(std::vector<uint8_t> & b, const std::string & s) {
    put32(b, uint32_t(s.size()));
    b.insert(b.end(), s.begin(), s.end());
}

struct Reader {
    const std::vector<uint8_t> & b;
    size_t pos = 0;
    bool ok = true;
    bool need(size_t n) { if (pos + n > b.size()) ok = false; return ok; }
    uint32_t u32() { if (!need(4)) return 0; uint32_t v = 0; for (int i = 3; i >= 0; --i) v = (v << 8) | b[pos + size_t(i)]; pos += 4; return v; }
    uint64_t u64() { if (!need(8)) return 0; uint64_t v = 0; for (int i = 7; i >= 0; --i) v = (v << 8) | b[pos + size_t(i)]; pos += 8; return v; }
    std::string str() {
        const uint32_t n = u32();
        if (!need(n)) return {};
        std::string s(reinterpret_cast<const char *>(b.data() + pos), n);
        pos += n;
        return s;
    }
};

} // namespace

struct brw_index {
    brw_model *        embedder = nullptr;
    brw_index_params   params{};
    std::string        embedder_id;
    int32_t            dim = 0;
    mutable std::mutex mtx;
    std::vector<Chunk> chunks;
};

namespace {

brw_status embed_text(brw_index * idx, const std::string & text, std::vector<float> & out) {
    out.assign(size_t(idx->dim), 0.f);
    int32_t dim = idx->dim;
    return brw_embed(idx->embedder, text.c_str(), out.data(), dim, &dim);
}

brw_status make_hits(const std::vector<std::pair<float, const Chunk *>> & top, brw_search_hit ** out, int32_t * n) {
    *out = nullptr;
    *n = 0;
    if (top.empty()) return BRW_OK;
    auto * hits = static_cast<brw_search_hit *>(calloc(top.size(), sizeof(brw_search_hit)));
    if (!hits) return fail(BRW_ERR_OUT_OF_MEMORY, "allocation failed");
    for (size_t i = 0; i < top.size(); ++i) {
        hits[i].doc_id      = dup_string(top[i].second->doc_id);
        hits[i].text        = dup_string(top[i].second->text);
        hits[i].chunk_index = top[i].second->index;
        hits[i].score       = top[i].first;
    }
    *out = hits;
    *n = int32_t(top.size());
    return BRW_OK;
}

} // namespace

extern "C" {

brw_index_params brw_index_default_params(void) {
    brw_index_params p;
    p.chunk_chars   = 800;
    p.overlap_chars = 120;
    return p;
}

brw_status brw_index_create(brw_model * embedder, const brw_index_params * params, brw_index ** out) {
    if (!embedder || !out) return fail(BRW_ERR_INVALID_ARG, "embedder and out_index are required");
    *out = nullptr;
    clear_error();
    auto idx = std::make_unique<brw_index>();
    idx->embedder = embedder;
    idx->params = params ? *params : brw_index_default_params();
    if (idx->params.chunk_chars <= 0) idx->params.chunk_chars = 800;
    if (idx->params.overlap_chars < 0) idx->params.overlap_chars = 0;
    idx->embedder_id = embedder_name(embedder);
    if (brw_status st = brw_embed(embedder, "x", nullptr, 0, &idx->dim); st != BRW_OK) return st;
    *out = idx.release();
    return BRW_OK;
}

void brw_index_free(brw_index * index) { delete index; }

int32_t brw_index_count(const brw_index * index) {
    if (!index) return 0;
    std::lock_guard<std::mutex> lock(index->mtx);
    return int32_t(index->chunks.size());
}

brw_status brw_index_add(brw_index * idx, const char * doc_id, const char * text, int32_t * out_chunks) {
    if (out_chunks) *out_chunks = 0;
    if (!idx || !doc_id || !*doc_id || !text) return fail(BRW_ERR_INVALID_ARG, "index, doc_id and text are required");
    clear_error();

    // Embed outside the lock: it is the slow part.
    std::vector<Chunk> fresh;
    int32_t i = 0;
    for (auto & t : chunk_text(text, size_t(idx->params.chunk_chars), size_t(idx->params.overlap_chars))) {
        Chunk c;
        c.doc_id = doc_id;
        c.index  = i++;
        c.text   = std::move(t);
        if (brw_status st = embed_text(idx, c.text, c.vec); st != BRW_OK) return st;
        fresh.push_back(std::move(c));
    }

    std::lock_guard<std::mutex> lock(idx->mtx);
    auto & v = idx->chunks;
    v.erase(std::remove_if(v.begin(), v.end(), [&](const Chunk & c) { return c.doc_id == doc_id; }), v.end());
    const int32_t n = int32_t(fresh.size());
    std::move(fresh.begin(), fresh.end(), std::back_inserter(v));
    if (out_chunks) *out_chunks = n;
    return BRW_OK;
}

brw_status brw_index_remove(brw_index * idx, const char * doc_id, int32_t * out_removed) {
    if (out_removed) *out_removed = 0;
    if (!idx || !doc_id) return fail(BRW_ERR_INVALID_ARG, "index and doc_id are required");
    std::lock_guard<std::mutex> lock(idx->mtx);
    auto & v = idx->chunks;
    const size_t before = v.size();
    v.erase(std::remove_if(v.begin(), v.end(), [&](const Chunk & c) { return c.doc_id == doc_id; }), v.end());
    if (out_removed) *out_removed = int32_t(before - v.size());
    return BRW_OK;
}

brw_status brw_index_search(brw_index * idx, const char * query, int32_t top_k, brw_search_hit ** out_hits,
                            int32_t * out_count) {
    if (out_hits) *out_hits = nullptr;
    if (out_count) *out_count = 0;
    if (!idx || !query || !out_hits || !out_count) return fail(BRW_ERR_INVALID_ARG, "index, query, out_hits and out_count are required");
    clear_error();
    if (top_k <= 0) top_k = 4;

    std::vector<float> q;
    if (brw_status st = embed_text(idx, query, q); st != BRW_OK) return st;

    std::lock_guard<std::mutex> lock(idx->mtx);
    std::vector<std::pair<float, const Chunk *>> scored;
    scored.reserve(idx->chunks.size());
    for (const auto & c : idx->chunks) {
        float dot = 0.f;
        for (int32_t d = 0; d < idx->dim; ++d) dot += q[size_t(d)] * c.vec[size_t(d)];
        scored.emplace_back(dot, &c);
    }
    const size_t k = std::min(scored.size(), size_t(top_k));
    std::partial_sort(scored.begin(), scored.begin() + long(k), scored.end(),
                      [](const auto & a, const auto & b) { return a.first > b.first; });
    scored.resize(k);
    return make_hits(scored, out_hits, out_count);
}

void brw_search_hits_free(brw_search_hit * hits, int32_t count) {
    if (!hits) return;
    for (int32_t i = 0; i < count; ++i) {
        free(hits[i].doc_id);
        free(hits[i].text);
    }
    free(hits);
}

brw_status brw_index_save(brw_index * idx, const char * path, const uint8_t key[32]) {
    if (!idx || !path) return fail(BRW_ERR_INVALID_ARG, "index and path are required");
    clear_error();
    std::vector<uint8_t> b;
    {
        std::lock_guard<std::mutex> lock(idx->mtx);
        b.insert(b.end(), kIndexMagic, kIndexMagic + 4);
        put32(b, kIndexVersion);
        put32(b, uint32_t(idx->dim));
        put32(b, uint32_t(idx->params.chunk_chars));
        put32(b, uint32_t(idx->params.overlap_chars));
        put_str(b, idx->embedder_id);
        put64(b, idx->chunks.size());
        for (const auto & c : idx->chunks) {
            put_str(b, c.doc_id);
            put32(b, uint32_t(c.index));
            put_str(b, c.text);
            const auto * f = reinterpret_cast<const uint8_t *>(c.vec.data());
            b.insert(b.end(), f, f + c.vec.size() * sizeof(float));
        }
    }
    brw_status st = key ? encrypt_buffer(b, path, key) : write_bytes(path, b);
    secure_zero(b.data(), b.size());
    return st;
}

brw_status brw_index_load(brw_model * embedder, const char * path, const uint8_t key[32], brw_index ** out) {
    if (!embedder || !path || !out) return fail(BRW_ERR_INVALID_ARG, "embedder, path and out_index are required");
    *out = nullptr;
    clear_error();

    std::vector<uint8_t> b;
    const bool encrypted = is_encrypted_file(path);
    if (encrypted && !key) return fail(BRW_ERR_DECRYPT, "index file is encrypted; a key is required");
    if (brw_status st = encrypted ? decrypt_file(path, key, b) : read_bytes(path, b); st != BRW_OK) return st;
    struct Wipe { std::vector<uint8_t> & v; ~Wipe() { secure_zero(v.data(), v.size()); } } wipe{b};

    if (b.size() < 8 || memcmp(b.data(), kIndexMagic, 4) != 0) return fail(BRW_ERR_IO, "not an burrowlm index file");
    Reader r{b, 4};
    if (r.u32() != kIndexVersion) return fail(BRW_ERR_UNSUPPORTED, "unsupported index version");

    auto idx = std::make_unique<brw_index>();
    idx->embedder = embedder;
    idx->dim = int32_t(r.u32());
    idx->params.chunk_chars = int32_t(r.u32());
    idx->params.overlap_chars = int32_t(r.u32());
    idx->embedder_id = r.str();

    int32_t model_dim = 0;
    if (brw_status st = brw_embed(embedder, "x", nullptr, 0, &model_dim); st != BRW_OK) return st;
    if (model_dim != idx->dim || embedder_name(embedder) != idx->embedder_id) {
        return fail(BRW_ERR_INVALID_ARG, "index was built with embedder '" + idx->embedder_id +
                                             "'; load that model or rebuild the index");
    }

    const uint64_t n = r.u64();
    for (uint64_t i = 0; i < n && r.ok; ++i) {
        Chunk c;
        c.doc_id = r.str();
        c.index = int32_t(r.u32());
        c.text = r.str();
        const size_t bytes = size_t(idx->dim) * sizeof(float);
        if (!r.need(bytes)) break;
        c.vec.resize(size_t(idx->dim));
        memcpy(c.vec.data(), b.data() + r.pos, bytes);
        r.pos += bytes;
        idx->chunks.push_back(std::move(c));
    }
    if (!r.ok || r.pos != b.size()) return fail(BRW_ERR_IO, "index file is truncated or corrupted");
    *out = idx.release();
    return BRW_OK;
}

brw_status brw_ask(brw_model * llm, brw_index * idx, const char * question, int32_t top_k, char ** out_answer,
                   brw_search_hit ** out_sources, int32_t * out_n_sources) {
    if (out_answer) *out_answer = nullptr;
    if (out_sources) *out_sources = nullptr;
    if (out_n_sources) *out_n_sources = 0;
    if (!llm || !idx || !question || !out_answer) return fail(BRW_ERR_INVALID_ARG, "llm, index, question and out_answer are required");
    clear_error();

    brw_search_hit * hits = nullptr;
    int32_t n = 0;
    if (brw_status st = brw_index_search(idx, question, top_k > 0 ? top_k : 4, &hits, &n); st != BRW_OK) return st;

    std::string context;
    for (int32_t i = 0; i < n; ++i) {
        context += "[" + std::to_string(i + 1) + "] (source: " + hits[i].doc_id + ")\n" + hits[i].text + "\n\n";
    }
    if (context.empty()) context = "(no documents)";

    brw_status st = brw_answer(llm, question, context.c_str(), out_answer);
    if (st == BRW_OK && out_sources && out_n_sources) {
        *out_sources = hits;
        *out_n_sources = n;
    } else {
        brw_search_hits_free(hits, n);
    }
    return st;
}

} // extern "C"
