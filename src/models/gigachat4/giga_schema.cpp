#include <algorithm>
#include <gufo/ext/json.hpp>
#include <sstream>
#include <stdexcept>

#include "giga_tools.hpp"
namespace gufo::models::gigachat4 {
namespace {
using json::Value;
std::string Join(const std::vector<std::string>& parts, std::string_view sep) {
  std::string out;
  for (const auto& p : parts) {
    if (!out.empty())
      out += sep;
    out += p;
  }
  return out;
}
std::string Literal(const Value& v) {
  return v.is_object() || v.is_array() ? "any" : v.dump();
}
void Comments(std::string& out, const std::string& text,
              const std::string& indent) {
  std::istringstream lines(text);
  std::string line;
  while (std::getline(lines, line))
    if (line.find_first_not_of(" \t\r") != std::string::npos)
      out += indent + "// " + line + "\n";
}
std::string Type(const Value& s, const std::string& indent, const Value& root,
                 std::vector<std::string> refs = {}, int depth = 0) {
  if (depth > 64)
    throw std::invalid_argument("GigaChat4 tool schema nesting exceeds 64");
  if (!s.is_object())
    return "any";
  auto nested = [&](const Value& v, const std::string& pad) {
    return Type(v, pad, root, refs, depth + 1);
  };
  if (auto ref = s.find("$ref"); ref && ref->is_string()) {
    const auto& path = ref->str();
    if (!path.starts_with("#/") || std::ranges::find(refs, path) != refs.end())
      return "any";
    const Value* target = &root;
    std::istringstream tokens(path.substr(2));
    std::string key;
    while (std::getline(tokens, key, '/')) {
      for (std::size_t p = 0; (p = key.find("~1", p)) != std::string::npos;)
        key.replace(p, 2, "/");
      for (std::size_t p = 0; (p = key.find("~0", p)) != std::string::npos;)
        key.replace(p, 2, "~");
      target = target ? target->find(key) : nullptr;
    }
    if (!target)
      return "any";
    refs.push_back(path);
    return Type(*target, indent, root, refs, depth + 1);
  }
  for (auto k : {"anyOf", "oneOf", "allOf"}) {
    if (auto branches = s.find(k); branches && branches->is_array()) {
      std::vector<std::string> parts;
      for (const auto& b : branches->items())
        parts.push_back("(" + nested(b, indent) + ")");
      return Join(parts, std::string_view(k) == "allOf" ? " & " : " | ");
    }
  }
  if (auto types = s.find("type"); types && types->is_array()) {
    std::vector<std::string> parts;
    for (const auto& t : types->items()) {
      auto member = s;
      member["type"] = t;
      parts.push_back("(" + nested(member, indent) + ")");
    }
    return Join(parts, " | ");
  }
  auto ty = s.member_str("type");
  const auto* props = s.find("properties");
  if (ty == "object" || ty == "dict" ||
      (ty.empty() && props && props->is_object())) {
    std::string out = "{\n";
    auto fields = props ? props->members() : Value::Object{};
    if (auto add = s.find("additionalProperties");
        add && (add->is_object() || add->as_bool()))
      fields.emplace_back("[key: string]",
                          add->is_object() ? *add : Value::object());
    for (const auto& [key, val] : fields) {
      Comments(out, val.member_str("description"), indent);
      for (const auto& [k, v] : val.members()) {
        constexpr std::string_view attrs =
            "|format|maxItems|maximum|minItems|minimum|pattern|minLength|"
            "maxLength|exclusiveMinimum|exclusiveMaximum|multipleOf|"
            "uniqueItems|minProperties|maxProperties|";
        if (!v.is_null() && attrs.find("|" + k + "|") != std::string_view::npos)
          out += indent + "// " + k + ": " + v.dump() + "\n";
      }
      bool required = key == "[key: string]";
      if (auto req = s.find("required"))
        for (const auto& r : req->items())
          required = required || r.str() == key;
      out += indent + key + (required ? "" : "?") + ": " +
             nested(val, indent + "  ") + ",";
      auto def = val.find("default");
      if (!def)
        def = val.find("defalut_value");
      if (def)
        out += " // default: " + def->dump();
      out += "\n";
    }
    return out + indent.substr(0, indent.size() >= 2 ? indent.size() - 2 : 0) +
           "}";
  }
  if (auto value = s.find("const"); value && ty != "boolean")
    return Literal(*value);
  if (auto values = s.find("enum");
      values && !values->empty() && ty != "boolean") {
    std::vector<std::string> parts;
    for (const auto& v : values->items())
      if (ty != "string" || v.is_string())
        parts.push_back(Literal(v));
    return Join(parts, " | ");
  }
  if (ty == "string") {
    const auto fmt = s.member_str("format");
    return fmt == "date" || fmt == "date-time" ? "Date" : "string";
  }
  if (ty == "integer" || ty == "int")
    return "integer";
  if (ty == "number" || ty == "float")
    return "number";
  if (ty == "boolean") {
    if (auto c = s.find("const"); c && c->is_bool())
      return c->dump();
    return "boolean";
  }
  if (ty == "null")
    return "null";
  if (ty == "array") {
    auto items = s.find("prefixItems");
    if (!items)
      items = s.find("items");
    if (items && items->is_array()) {
      std::vector<std::string> parts;
      for (const auto& v : items->items())
        parts.push_back(nested(v, indent));
      return "[" + Join(parts, ", ") + "]";
    }
    if (items && items->is_object())
      return "(" + nested(*items, indent) + ")[]";
    return "Array<any>";
  }
  return s.contains("not") ? "unknown" : "any";
}
}  // namespace
std::string GigaToolDescriptions(std::span<const ext::ChatTool> tools) {
  std::string out = "namespace functions {\n";
  for (const auto& t : tools) {
    if (t.name.find_first_of("\"<>\r\n") != std::string::npos)
      throw std::invalid_argument("invalid GigaChat4 tool name");
    Comments(out, t.description, "");
    const auto params = json::parse(t.parameters_json);
    const auto* props = params.find("properties");
    out += "type " + t.name + " = " +
           (props && !props->empty() ? "(_: " + Type(params, "  ", params) + ")"
                                     : "()") +
           " => ";
    auto result = Value::object();
    if (!t.definition_json.empty()) {
      auto definition = json::parse(t.definition_json);
      const auto* f = definition.find("function");
      if (f)
        if (const auto* ret = f->find("return_parameters"))
          result = *ret;
    }
    const auto* retprops = result.find("properties");
    out +=
        (retprops && !retprops->empty() ? Type(result, "  ", result) : "any") +
        ";\n\n";
  }
  return out + "} // namespace functions\n\n";
}
}  // namespace gufo::models::gigachat4
