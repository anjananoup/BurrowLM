// Encrypted model container (.brwm)
//
//   header (48 bytes, little endian)
//     0  magic       "BRWM"
//     4  version     u32 = 1
//     8  chunk_size  u32
//    12  reserved    u32 = 0
//    16  plain_size  u64
//    24  nonce       24 bytes (random, XChaCha20)
//   then ceil(plain_size / chunk_size) chunks: ciphertext || 16-byte MAC
//
// Each chunk is sealed with Monocypher's authenticated stream
// (XChaCha20-Poly1305 with key ratcheting). Associated data for every chunk is
// the full header plus one byte that is 1 for the final chunk, so the header
// cannot be altered and truncation / reordering / chunk dropping is detected.

#include "internal.hpp"

#include <monocypher.h>

#include <cstdio>
#include <cstring>
#include <memory>

#if defined(_WIN32)
#  include <windows.h>
#  include <bcrypt.h>
#  if defined(_MSC_VER)
#    pragma comment(lib, "bcrypt.lib")
#  endif
#elif defined(__APPLE__) || defined(__ANDROID__) || defined(__FreeBSD__) || defined(__OpenBSD__)
#  include <stdlib.h> // arc4random_buf
#else
#  include <sys/random.h>
#endif

namespace burrowlm {

namespace {

constexpr char     kMagic[4]  = {'B', 'R', 'W', 'M'};
constexpr uint32_t kVersion   = 1;
constexpr size_t   kHeader    = 48;
constexpr size_t   kMac       = 16;

void put_u32(uint8_t * p, uint32_t v) { for (int i = 0; i < 4; ++i) p[i] = uint8_t(v >> (8 * i)); }
void put_u64(uint8_t * p, uint64_t v) { for (int i = 0; i < 8; ++i) p[i] = uint8_t(v >> (8 * i)); }
uint32_t get_u32(const uint8_t * p) { uint32_t v = 0; for (int i = 3; i >= 0; --i) v = (v << 8) | p[i]; return v; }
uint64_t get_u64(const uint8_t * p) { uint64_t v = 0; for (int i = 7; i >= 0; --i) v = (v << 8) | p[i]; return v; }

struct FileCloser { void operator()(FILE * f) const { if (f) fclose(f); } };
using FilePtr = std::unique_ptr<FILE, FileCloser>;

FilePtr open_file(const std::string & path, const char * mode) {
#if defined(_WIN32)
    // Support non-ASCII paths on Windows.
    int wlen = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
    std::wstring wpath(wlen, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, wpath.data(), wlen);
    std::wstring wmode(mode, mode + strlen(mode));
    return FilePtr(_wfopen(wpath.c_str(), wmode.c_str()));
#else
    return FilePtr(fopen(path.c_str(), mode));
#endif
}

int64_t file_size(FILE * f) {
#if defined(_WIN32)
    _fseeki64(f, 0, SEEK_END);
    int64_t n = _ftelli64(f);
    _fseeki64(f, 0, SEEK_SET);
#else
    fseeko(f, 0, SEEK_END);
    int64_t n = ftello(f);
    fseeko(f, 0, SEEK_SET);
#endif
    return n;
}

void make_ad(const uint8_t header[kHeader], bool last, uint8_t ad[kHeader + 1]) {
    memcpy(ad, header, kHeader);
    ad[kHeader] = last ? 1 : 0;
}

} // namespace

void secure_zero(void * p, size_t n) {
    if (p && n) crypto_wipe(p, n);
}

bool random_bytes(uint8_t * out, size_t n) {
#if defined(_WIN32)
    return BCryptGenRandom(nullptr, out, (ULONG) n, BCRYPT_USE_SYSTEM_PREFERRED_RNG) == 0;
#elif defined(__APPLE__) || defined(__ANDROID__) || defined(__FreeBSD__) || defined(__OpenBSD__)
    arc4random_buf(out, n);
    return true;
#else
    size_t got = 0;
    while (got < n) {
        ssize_t r = getrandom(out + got, n - got, 0);
        if (r <= 0) return false;
        got += size_t(r);
    }
    return true;
#endif
}

namespace {

// Encrypts plain_size bytes pulled from `read` (which fills exactly n bytes)
// into a new .brwm file at `out`.
template <typename Reader>
brw_status encrypt_stream(Reader && read, int64_t plain_size, const std::string & out, const uint8_t key[32]) {
    if (plain_size <= 0) return fail(BRW_ERR_INVALID_ARG, "nothing to encrypt");
    FilePtr fout = open_file(out, "wb");
    if (!fout) return fail(BRW_ERR_IO, "cannot create output file: " + out);

    uint8_t header[kHeader] = {};
    memcpy(header, kMagic, 4);
    put_u32(header + 4, kVersion);
    put_u32(header + 8, kCryptoChunkSize);
    put_u32(header + 12, 0);
    put_u64(header + 16, uint64_t(plain_size));
    if (!random_bytes(header + 24, 24)) return fail(BRW_ERR_INTERNAL, "OS random generator failed");

    if (fwrite(header, 1, kHeader, fout.get()) != kHeader) return fail(BRW_ERR_IO, "write failed: " + out);

    crypto_aead_ctx ctx;
    crypto_aead_init_x(&ctx, key, header + 24);

    std::vector<uint8_t> plain(kCryptoChunkSize), cipher(kCryptoChunkSize);
    uint8_t mac[kMac];
    uint8_t ad[kHeader + 1];
    int64_t remaining = plain_size;
    brw_status st = BRW_OK;
    while (remaining > 0) {
        const size_t n = size_t(remaining < int64_t(kCryptoChunkSize) ? remaining : kCryptoChunkSize);
        if (!read(plain.data(), n)) { st = fail(BRW_ERR_IO, "read failed while encrypting"); break; }
        remaining -= int64_t(n);
        make_ad(header, remaining == 0, ad);
        crypto_aead_write(&ctx, cipher.data(), mac, ad, sizeof ad, plain.data(), n);
        if (fwrite(cipher.data(), 1, n, fout.get()) != n || fwrite(mac, 1, kMac, fout.get()) != kMac) {
            st = fail(BRW_ERR_IO, "write failed: " + out);
            break;
        }
    }
    crypto_wipe(&ctx, sizeof ctx);
    secure_zero(plain.data(), plain.size());
    if (st == BRW_OK && fflush(fout.get()) != 0) st = fail(BRW_ERR_IO, "write failed: " + out);
    return st;
}

} // namespace

brw_status encrypt_file(const std::string & in, const std::string & out, const uint8_t key[32]) {
    FilePtr fin = open_file(in, "rb");
    if (!fin) return fail(BRW_ERR_IO, "cannot open input file: " + in);
    const int64_t plain_size = file_size(fin.get());
    if (plain_size <= 0) return fail(BRW_ERR_IO, "input file is empty: " + in);
    FILE * f = fin.get();
    return encrypt_stream([f](uint8_t * dst, size_t n) { return fread(dst, 1, n, f) == n; }, plain_size, out, key);
}

brw_status encrypt_buffer(const std::vector<uint8_t> & data, const std::string & out, const uint8_t key[32]) {
    size_t off = 0;
    return encrypt_stream([&](uint8_t * dst, size_t n) {
        if (off + n > data.size()) return false;
        memcpy(dst, data.data() + off, n);
        off += n;
        return true;
    }, int64_t(data.size()), out, key);
}

brw_status write_bytes(const std::string & path, const std::vector<uint8_t> & data) {
    FilePtr f = open_file(path, "wb");
    if (!f) return fail(BRW_ERR_IO, "cannot create file: " + path);
    if (fwrite(data.data(), 1, data.size(), f.get()) != data.size() || fflush(f.get()) != 0) {
        return fail(BRW_ERR_IO, "write failed: " + path);
    }
    return BRW_OK;
}

brw_status read_bytes(const std::string & path, std::vector<uint8_t> & data) {
    FilePtr f = open_file(path, "rb");
    if (!f) return fail(BRW_ERR_IO, "cannot open file: " + path);
    const int64_t n = file_size(f.get());
    if (n < 0) return fail(BRW_ERR_IO, "cannot read file: " + path);
    data.resize(size_t(n));
    if (n > 0 && fread(data.data(), 1, size_t(n), f.get()) != size_t(n)) return fail(BRW_ERR_IO, "read failed: " + path);
    return BRW_OK;
}

bool is_encrypted_file(const std::string & path) {
    FilePtr f = open_file(path, "rb");
    char magic[4];
    return f && fread(magic, 1, 4, f.get()) == 4 && memcmp(magic, kMagic, 4) == 0;
}

brw_status decrypt_file(const std::string & in, const uint8_t key[32], std::vector<uint8_t> & plain) {
    FilePtr fin = open_file(in, "rb");
    if (!fin) return fail(BRW_ERR_IO, "cannot open model file: " + in);
    const int64_t total = file_size(fin.get());

    uint8_t header[kHeader];
    if (total < int64_t(kHeader) || fread(header, 1, kHeader, fin.get()) != kHeader || memcmp(header, kMagic, 4) != 0) {
        return fail(BRW_ERR_DECRYPT, "not an encrypted burrowlm model (bad header)");
    }
    if (get_u32(header + 4) != kVersion) return fail(BRW_ERR_UNSUPPORTED, "unsupported encrypted model version");
    const uint32_t chunk      = get_u32(header + 8);
    const uint64_t plain_size = get_u64(header + 16);
    if (chunk == 0 || chunk > (64u << 20)) return fail(BRW_ERR_DECRYPT, "corrupted header (chunk size)");

    const uint64_t n_chunks = (plain_size + chunk - 1) / chunk;
    if (uint64_t(total) != kHeader + plain_size + n_chunks * kMac) {
        return fail(BRW_ERR_DECRYPT, "encrypted model is truncated or corrupted");
    }

    try {
        plain.resize(size_t(plain_size));
    } catch (const std::bad_alloc &) {
        return fail(BRW_ERR_OUT_OF_MEMORY, "not enough memory to decrypt model");
    }

    crypto_aead_ctx ctx;
    crypto_aead_init_x(&ctx, key, header + 24);
    std::vector<uint8_t> cipher(chunk);
    uint8_t mac[kMac];
    uint8_t ad[kHeader + 1];
    uint64_t off = 0;
    for (uint64_t i = 0; i < n_chunks; ++i) {
        const size_t n = size_t(plain_size - off < chunk ? plain_size - off : chunk);
        if (fread(cipher.data(), 1, n, fin.get()) != n || fread(mac, 1, kMac, fin.get()) != kMac) {
            crypto_wipe(&ctx, sizeof ctx);
            secure_zero(plain.data(), plain.size());
            plain.clear();
            return fail(BRW_ERR_IO, "read failed: " + in);
        }
        make_ad(header, i + 1 == n_chunks, ad);
        if (crypto_aead_read(&ctx, plain.data() + off, mac, ad, sizeof ad, cipher.data(), n) != 0) {
            crypto_wipe(&ctx, sizeof ctx);
            secure_zero(plain.data(), plain.size());
            plain.clear();
            return fail(BRW_ERR_DECRYPT, "decryption failed: wrong key or file has been modified");
        }
        off += n;
    }
    crypto_wipe(&ctx, sizeof ctx);
    return BRW_OK;
}

} // namespace burrowlm
