// Small GBNF builders used to constrain task outputs.

#include "internal.hpp"

#include <cstdio>

namespace burrowlm {

std::string gbnf_escape(const std::string & s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    snprintf(buf, sizeof buf, "\\x%02X", c);
                    out += buf;
                } else {
                    out += char(c);
                }
        }
    }
    return out;
}

std::string grammar_choice(const std::vector<std::string> & options) {
    std::string g = "root ::= ";
    for (size_t i = 0; i < options.size(); ++i) {
        if (i) g += " | ";
        g += "\"" + gbnf_escape(options[i]) + "\"";
    }
    g += "\n";
    return g;
}

// Generic JSON value rules (adapted from llama.cpp grammars/json.gbnf, MIT).
static const char * kJsonValueRules = R"(
value  ::= object | array | string | number | ("true" | "false" | "null") ws
object ::= "{" ws ( string ":" ws value ("," ws string ":" ws value)* )? "}" ws
array  ::= "[" ws ( value ("," ws value)* )? "]" ws
string ::= "\"" ( [^"\\\x7F\x00-\x1F] | "\\" (["\\bfnrt] | "u" [0-9a-fA-F]{4}) )* "\"" ws
number ::= ("-"? ([0-9] | [1-9] [0-9]{0,15})) ("." [0-9]+)? ([eE] [-+]? [0-9] [1-9]{0,15})? ws
ws     ::= | " " | "\n" [ \t]{0,20}
)";

std::string grammar_json_object(const std::vector<std::string> & keys) {
    std::string g;
    if (keys.empty()) {
        g = "root ::= object\n";
    } else {
        g = "root ::= \"{\" ws ";
        for (size_t i = 0; i < keys.size(); ++i) {
            if (i) g += "\",\" ws ";
            // the key itself is a JSON string literal inside a GBNF literal
            std::string json_key = "\"" + gbnf_escape(keys[i]) + "\"";
            g += "\"" + gbnf_escape(json_key) + "\" ws \":\" ws value ";
        }
        g += "\"}\" ws\n";
    }
    g += kJsonValueRules;
    return g;
}

size_t utf8_incomplete_tail(const std::string & s) {
    // Walk back at most 3 bytes looking for the lead byte of the last sequence.
    const size_t n = s.size();
    for (size_t back = 1; back <= 4 && back <= n; ++back) {
        const unsigned char c = (unsigned char) s[n - back];
        if ((c & 0xC0) == 0x80) continue; // continuation byte
        size_t need = 1;
        if ((c & 0xE0) == 0xC0) need = 2;
        else if ((c & 0xF0) == 0xE0) need = 3;
        else if ((c & 0xF8) == 0xF0) need = 4;
        return need > back ? back : 0;
    }
    return 0;
}

} // namespace burrowlm
