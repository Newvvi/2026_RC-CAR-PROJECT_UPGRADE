#include "Json.h"

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>

namespace rc {

class JsonParser {
public:
    explicit JsonParser(const std::string& s) : s_(s) {}

    bool run(Json& out, std::string& error) {
        if (!value(out, 0)) {
            error = error_ + " at offset " + std::to_string(pos_);
            return false;
        }
        ws();
        if (pos_ != s_.size()) {
            error = "trailing characters at offset " + std::to_string(pos_);
            return false;
        }
        return true;
    }

private:
    bool fail(const char* m) {
        error_ = m;
        return false;
    }
    void ws() {
        while (pos_ < s_.size()) {
            const char c = s_[pos_];
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
                ++pos_;
            } else if (c == '/' && pos_ + 1 < s_.size() && s_[pos_ + 1] == '/') {  // allow // comments in config
                while (pos_ < s_.size() && s_[pos_] != '\n') ++pos_;
            } else {
                break;
            }
        }
    }
    bool literal(const char* word) {
        std::size_t n = 0;
        while (word[n]) ++n;
        if (s_.compare(pos_, n, word) != 0) return false;
        pos_ += n;
        return true;
    }
    bool value(Json& out, int depth) {
        if (depth > 64) return fail("nesting too deep");
        ws();
        if (pos_ >= s_.size()) return fail("unexpected end");
        const char c = s_[pos_];
        if (c == '{') return object(out, depth);
        if (c == '[') return array(out, depth);
        if (c == '"') {
            out.type_ = Json::Type::String;
            return string(out.string_);
        }
        if (literal("true")) { out.type_ = Json::Type::Bool; out.bool_ = true; return true; }
        if (literal("false")) { out.type_ = Json::Type::Bool; out.bool_ = false; return true; }
        if (literal("null")) { out.type_ = Json::Type::Null; return true; }
        return number(out);
    }
    bool number(Json& out) {
        // Only JSON number characters: rejects nan/inf/hex that strtod would accept.
        std::size_t end0 = pos_;
        while (end0 < s_.size() && std::strchr("+-0123456789.eE", s_[end0]) != nullptr) ++end0;
        if (end0 == pos_) return fail("invalid value");
        const std::string token = s_.substr(pos_, end0 - pos_);
        const char* begin = token.c_str();
        char* end = nullptr;
        const double v = std::strtod(begin, &end);
        if (end == begin || *end != '\0' || !std::isfinite(v)) return fail("invalid number");
        pos_ = end0;
        out.type_ = Json::Type::Number;
        out.number_ = v;
        return true;
    }
    static void appendUtf8(std::string& o, unsigned cp) {
        if (cp < 0x80) {
            o.push_back(static_cast<char>(cp));
        } else if (cp < 0x800) {
            o.push_back(static_cast<char>(0xC0 | (cp >> 6)));
            o.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else if (cp < 0x10000) {
            o.push_back(static_cast<char>(0xE0 | (cp >> 12)));
            o.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            o.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else {
            o.push_back(static_cast<char>(0xF0 | (cp >> 18)));
            o.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
            o.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            o.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
    }
    bool hex4(unsigned& cp) {
        if (pos_ + 4 > s_.size()) return fail("bad \\u escape");
        cp = 0;
        for (int i = 0; i < 4; ++i) {
            const char h = s_[pos_++];
            cp <<= 4;
            if (h >= '0' && h <= '9') cp |= static_cast<unsigned>(h - '0');
            else if (h >= 'a' && h <= 'f') cp |= static_cast<unsigned>(h - 'a' + 10);
            else if (h >= 'A' && h <= 'F') cp |= static_cast<unsigned>(h - 'A' + 10);
            else return fail("bad \\u escape");
        }
        return true;
    }
    bool string(std::string& out) {
        ++pos_;  // opening quote
        out.clear();
        while (pos_ < s_.size()) {
            const char c = s_[pos_++];
            if (c == '"') return true;
            if (c != '\\') {
                out.push_back(c);
                continue;
            }
            if (pos_ >= s_.size()) break;
            const char e = s_[pos_++];
            switch (e) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    unsigned cp;
                    if (!hex4(cp)) return false;
                    if (cp >= 0xD800 && cp <= 0xDBFF && pos_ + 6 <= s_.size() && s_[pos_] == '\\' && s_[pos_ + 1] == 'u') {
                        pos_ += 2;
                        unsigned lo;
                        if (!hex4(lo)) return false;
                        if (lo < 0xDC00 || lo > 0xDFFF) return fail("bad surrogate pair");
                        cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                    }
                    appendUtf8(out, cp);
                    break;
                }
                default: return fail("bad escape");
            }
        }
        return fail("unterminated string");
    }
    bool array(Json& out, int depth) {
        ++pos_;
        out.type_ = Json::Type::Array;
        ws();
        if (pos_ < s_.size() && s_[pos_] == ']') { ++pos_; return true; }
        while (true) {
            Json item;
            if (!value(item, depth + 1)) return false;
            out.array_.push_back(std::move(item));
            ws();
            if (pos_ >= s_.size()) return fail("unterminated array");
            if (s_[pos_] == ',') { ++pos_; continue; }
            if (s_[pos_] == ']') { ++pos_; return true; }
            return fail("expected , or ]");
        }
    }
    bool object(Json& out, int depth) {
        ++pos_;
        out.type_ = Json::Type::Object;
        ws();
        if (pos_ < s_.size() && s_[pos_] == '}') { ++pos_; return true; }
        while (true) {
            ws();
            if (pos_ >= s_.size() || s_[pos_] != '"') return fail("expected key");
            std::string key;
            if (!string(key)) return false;
            ws();
            if (pos_ >= s_.size() || s_[pos_] != ':') return fail("expected :");
            ++pos_;
            Json item;
            if (!value(item, depth + 1)) return false;
            out.object_[key] = std::move(item);
            ws();
            if (pos_ >= s_.size()) return fail("unterminated object");
            if (s_[pos_] == ',') { ++pos_; continue; }
            if (s_[pos_] == '}') { ++pos_; return true; }
            return fail("expected , or }");
        }
    }

    const std::string& s_;
    std::size_t pos_ = 0;
    std::string error_;
};

bool Json::parse(const std::string& text, Json& out, std::string& error) {
    out = Json{};
    return JsonParser(text).run(out, error);
}

bool Json::parseFile(const std::string& path, Json& out, std::string& error) {
    std::ifstream in(path);
    if (!in) {
        error = "cannot open " + path;
        return false;
    }
    std::stringstream ss;
    ss << in.rdbuf();
    if (!parse(ss.str(), out, error)) {
        error = path + ": " + error;
        return false;
    }
    return true;
}

const Json& Json::operator[](const std::string& key) const {
    static const Json kNull;
    if (type_ != Type::Object) return kNull;
    const auto it = object_.find(key);
    return it == object_.end() ? kNull : it->second;
}

const Json& Json::at(std::size_t i) const {
    static const Json kNull;
    return (type_ == Type::Array && i < array_.size()) ? array_[i] : kNull;
}

bool Json::has(const std::string& key) const { return type_ == Type::Object && object_.count(key) > 0; }

std::size_t Json::size() const {
    if (type_ == Type::Array) return array_.size();
    if (type_ == Type::Object) return object_.size();
    return 0;
}

std::vector<std::string> Json::strings() const {
    std::vector<std::string> out;
    for (const auto& v : array_)
        if (v.type_ == Type::String) out.push_back(v.string_);
    return out;
}

}  // namespace rc
