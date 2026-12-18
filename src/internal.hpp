// Internal helpers shared between odl source files. Not part of the public API.
#pragma once

#include "odl/odl.h"

#include <cstdint>
#include <string>
#include <vector>

namespace odl {

// ---- errors -----------------------------------------------------------------
void        set_error(const std::string & msg);
void        clear_error();
odl_status  fail(odl_status code, const std::string & msg);
char *      dup_string(const std::string & s);

// ---- crypto (crypto.cpp) ----------------------------------------------------
constexpr uint32_t kCryptoChunkSize = 1u << 20; // 1 MiB

bool       random_bytes(uint8_t * out, size_t n);
odl_status encrypt_file(const std::string & in, const std::string & out, const uint8_t key[32]);
odl_status encrypt_buffer(const std::vector<uint8_t> & data, const std::string & out, const uint8_t key[32]);
// Decrypts the whole file into `plain` (caller must wipe it after use).
odl_status decrypt_file(const std::string & in, const uint8_t key[32], std::vector<uint8_t> & plain);
void       secure_zero(void * p, size_t n);
bool       is_encrypted_file(const std::string & path);
odl_status write_bytes(const std::string & path, const std::vector<uint8_t> & data);
odl_status read_bytes(const std::string & path, std::vector<uint8_t> & data);

// ---- device (device.cpp) ----------------------------------------------------
void query_ram(int64_t & total, int64_t & available);
void query_device(odl_device_info & info); // RAM + GPU (needs backend loaded)

// ---- grammar helpers (grammar.cpp) ------------------------------------------
std::string gbnf_escape(const std::string & s);
std::string grammar_choice(const std::vector<std::string> & options);
std::string grammar_json_object(const std::vector<std::string> & keys); // empty keys = any object

// ---- rag (rag.cpp) -----------------------------------------------------------
std::vector<std::string> chunk_text(const std::string & text, size_t chunk_chars, size_t overlap_chars);

// ---- utf8 -------------------------------------------------------------------
// Number of bytes at the end of `s` that form an incomplete UTF-8 sequence.
size_t utf8_incomplete_tail(const std::string & s);

} // namespace odl
