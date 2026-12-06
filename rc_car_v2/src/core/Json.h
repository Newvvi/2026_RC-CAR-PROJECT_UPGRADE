#pragma once
// Minimal JSON reader for config files (no external dependency).
// Supports objects, arrays, strings (\uXXXX -> UTF-8), numbers, true/false/null.
#include <map>
#include <string>
#include <vector>

namespace rc {

class Json {
public:
    enum class Type { Null, Bool, Number, String, Array, Object };

    Json() = default;
    static bool parse(const std::string& text, Json& out, std::string& error);
    static bool parseFile(const std::string& path, Json& out, std::string& error);

    Type type() const { return type_; }
    bool isNull() const { return type_ == Type::Null; }
    bool isObject() const { return type_ == Type::Object; }
    bool isArray() const { return type_ == Type::Array; }

    // Object member lookup; returns a shared null value when missing.
    const Json& operator[](const std::string& key) const;
    const Json& at(std::size_t i) const;
    bool has(const std::string& key) const;
    std::size_t size() const;
    const std::vector<Json>& items() const { return array_; }
    const std::map<std::string, Json>& members() const { return object_; }

    // Typed getters with defaults (wrong type -> default).
    double num(double def = 0.0) const { return type_ == Type::Number ? number_ : def; }
    int integer(int def = 0) const {
        if (type_ != Type::Number || !(number_ >= -2147483648.0 && number_ <= 2147483647.0)) return def;
        return static_cast<int>(number_);
    }
    bool boolean(bool def = false) const { return type_ == Type::Bool ? bool_ : def; }
    std::string str(const std::string& def = {}) const { return type_ == Type::String ? string_ : def; }
    std::vector<std::string> strings() const;

private:
    friend class JsonParser;
    Type type_ = Type::Null;
    bool bool_ = false;
    double number_ = 0.0;
    std::string string_;
    std::vector<Json> array_;
    std::map<std::string, Json> object_;
};

}  // namespace rc
