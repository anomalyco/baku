#pragma once

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "bsg_reader.h"

#include "graph/node_enum.h"
#include "graph/node_type.h"
#include "util/param.h"
#include "util/transform.h"
#include "util/types_float3.h"

namespace ba
{
namespace registry_detail
{

using namespace ccl;

inline void append_json_string(std::string &out, std::string_view value)
{
  static constexpr char hex_digits[] = "0123456789abcdef";
  out += '"';
  for (const unsigned char c : value) {
    switch (c) {
    case '"':
      out += "\\\"";
      break;
    case '\\':
      out += "\\\\";
      break;
    case '\b':
      out += "\\b";
      break;
    case '\f':
      out += "\\f";
      break;
    case '\n':
      out += "\\n";
      break;
    case '\r':
      out += "\\r";
      break;
    case '\t':
      out += "\\t";
      break;
    default:
      if (c < 0x20) {
        out += "\\u00";
        out += hex_digits[c >> 4];
        out += hex_digits[c & 0xf];
      } else {
        out += static_cast<char>(c);
      }
      break;
    }
  }
  out += '"';
}

inline void append_integer(std::string &out, int64_t value)
{
  char buffer[32];
  const auto result = std::to_chars(buffer, buffer + sizeof(buffer), value);
  if (result.ec == std::errc()) {
    out.append(buffer, result.ptr);
  } else {
    out += "null";
  }
}

inline void append_unsigned(std::string &out, uint64_t value)
{
  char buffer[32];
  const auto result = std::to_chars(buffer, buffer + sizeof(buffer), value);
  if (result.ec == std::errc()) {
    out.append(buffer, result.ptr);
  } else {
    out += "null";
  }
}

inline void append_float(std::string &out, float value)
{
  if (!std::isfinite(value)) {
    out += "null";
    return;
  }
  char buffer[64];
  const auto result = std::to_chars(buffer, buffer + sizeof(buffer), value);
  if (result.ec == std::errc()) {
    out.append(buffer, result.ptr);
  } else {
    out += "null";
  }
}

inline void append_float2(std::string &out, float2 value)
{
  out += '[';
  append_float(out, value.x);
  out += ',';
  append_float(out, value.y);
  out += ']';
}

inline void append_float3(std::string &out, float x, float y, float z)
{
  out += '[';
  append_float(out, x);
  out += ',';
  append_float(out, y);
  out += ',';
  append_float(out, z);
  out += ']';
}

inline void append_float3(std::string &out, float3 value)
{
  append_float3(out, value.x, value.y, value.z);
}

inline void append_float3(std::string &out, packed_float3 value)
{
  append_float3(out, value.x, value.y, value.z);
}

inline void append_transform(std::string &out, const Transform &t)
{
  out += '[';
  append_float(out, t.x.x);
  out += ',';
  append_float(out, t.x.y);
  out += ',';
  append_float(out, t.x.z);
  out += ',';
  append_float(out, t.x.w);
  out += ',';
  append_float(out, t.y.x);
  out += ',';
  append_float(out, t.y.y);
  out += ',';
  append_float(out, t.y.z);
  out += ',';
  append_float(out, t.y.w);
  out += ',';
  append_float(out, t.z.x);
  out += ',';
  append_float(out, t.z.y);
  out += ',';
  append_float(out, t.z.z);
  out += ',';
  append_float(out, t.z.w);
  out += ']';
}

template <typename T, typename Fn>
inline void append_array(std::string &out, const void *default_value, Fn &&append_value)
{
  out += '[';
  if (default_value != nullptr) {
    const T &values = *static_cast<const T *>(default_value);
    bool first = true;
    for (const auto &value : values) {
      if (!first) {
        out += ',';
      }
      first = false;
      append_value(value);
    }
  }
  out += ']';
}

inline void append_default_value(std::string &out, const SocketType &socket)
{
  if (socket.default_value == nullptr || socket.type == SocketType::UNDEFINED ||
      socket.type == SocketType::CLOSURE) {
    out += "null";
    return;
  }

  switch (socket.type) {
  case SocketType::BOOLEAN:
    out += *static_cast<const bool *>(socket.default_value) ? "true" : "false";
    break;
  case SocketType::FLOAT:
    append_float(out, *static_cast<const float *>(socket.default_value));
    break;
  case SocketType::INT:
  case SocketType::ENUM:
    append_integer(out, *static_cast<const int *>(socket.default_value));
    break;
  case SocketType::UINT:
    append_unsigned(out, *static_cast<const uint *>(socket.default_value));
    break;
  case SocketType::UINT64:
    append_unsigned(out, *static_cast<const uint64_t *>(socket.default_value));
    break;
  case SocketType::COLOR:
  case SocketType::VECTOR:
  case SocketType::POINT:
  case SocketType::NORMAL:
    append_float3(out, *static_cast<const float3 *>(socket.default_value));
    break;
  case SocketType::POINT2:
    append_float2(out, *static_cast<const float2 *>(socket.default_value));
    break;
  case SocketType::STRING: {
    const ustring &value = *static_cast<const ustring *>(socket.default_value);
    const char *text = value.c_str();
    append_json_string(out, text ? std::string_view(text) : std::string_view());
    break;
  }
  case SocketType::TRANSFORM:
    append_transform(out, *static_cast<const Transform *>(socket.default_value));
    break;
  case SocketType::NODE:
    /* Never dereference a node pointer during reflection. */
    out += "null";
    break;
  case SocketType::BOOLEAN_ARRAY:
    append_array<array<bool>>(out, socket.default_value,
                              [&](bool value) { out += value ? "true" : "false"; });
    break;
  case SocketType::FLOAT_ARRAY:
    append_array<array<float>>(out, socket.default_value,
                               [&](float value) { append_float(out, value); });
    break;
  case SocketType::INT_ARRAY:
    append_array<array<int>>(out, socket.default_value,
                             [&](int value) { append_integer(out, value); });
    break;
  case SocketType::COLOR_ARRAY:
  case SocketType::VECTOR_ARRAY:
  case SocketType::POINT_ARRAY:
  case SocketType::NORMAL_ARRAY:
    append_array<array<packed_float3>>(
        out, socket.default_value, [&](const packed_float3 &value) { append_float3(out, value); });
    break;
  case SocketType::POINT2_ARRAY:
    append_array<array<float2>>(out, socket.default_value,
                                [&](float2 value) { append_float2(out, value); });
    break;
  case SocketType::STRING_ARRAY:
    append_array<array<ustring>>(out, socket.default_value, [&](const ustring &value) {
      const char *text = value.c_str();
      append_json_string(out, text ? std::string_view(text) : std::string_view());
    });
    break;
  case SocketType::TRANSFORM_ARRAY:
    append_array<array<Transform>>(out, socket.default_value,
                                   [&](const Transform &value) { append_transform(out, value); });
    break;
  case SocketType::NODE_ARRAY:
    append_array<array<Node *>>(out, socket.default_value,
                                [&](Node * /*value*/) { out += "null"; });
    break;
  case SocketType::UNDEFINED:
  case SocketType::CLOSURE:
  case SocketType::NUM_TYPES:
    out += "null";
    break;
  }
}

inline void append_enum(std::string &out, const NodeEnum &enum_values)
{
  std::vector<std::pair<std::string, int>> members;
  for (const auto &entry : enum_values) {
    const char *name = entry.first.c_str();
    members.emplace_back(name ? name : "", entry.second);
  }
  std::sort(members.begin(), members.end(), [](const auto &a, const auto &b) {
    return std::string_view(a.first) < std::string_view(b.first);
  });

  out += ",\"enum\":[";
  bool first = true;
  for (const auto &member : members) {
    if (!first) {
      out += ',';
    }
    first = false;
    out += "{\"name\":";
    append_json_string(out, member.first);
    out += ",\"value\":";
    append_integer(out, member.second);
    out += '}';
  }
  out += ']';
}

inline void append_socket(std::string &out, const SocketType &socket, bool input)
{
  out += "{\"name\":";
  const char *name = socket.name.c_str();
  append_json_string(out, name ? std::string_view(name) : std::string_view());
  out += ",\"direction\":\"";
  out += input ? "input" : "output";
  out += "\",\"type\":";
  append_json_string(out, SocketType::type_name(socket.type).c_str());
  out += ",\"flags\":";
  append_integer(out, static_cast<int64_t>(socket.flags));
  out += ",\"default\":";
  append_default_value(out, socket);
  if (socket.enum_values != nullptr && !socket.enum_values->empty()) {
    append_enum(out, *socket.enum_values);
  }
  out += '}';
}

inline std::vector<const SocketType *>
visible_sockets(const vector<SocketType, std::allocator<SocketType>> &sockets)
{
  std::vector<const SocketType *> visible;
  for (const SocketType &socket : sockets) {
    if ((socket.flags & SocketType::INTERNAL) == 0) {
      visible.push_back(&socket);
    }
  }
  std::sort(visible.begin(), visible.end(), [](const SocketType *a, const SocketType *b) {
    const char *an = a->name.c_str();
    const char *bn = b->name.c_str();
    return std::string_view(an ? an : "") < std::string_view(bn ? bn : "");
  });
  return visible;
}

inline void append_socket_list(std::string &out,
                               const vector<SocketType, std::allocator<SocketType>> &sockets,
                               bool input)
{
  out += '[';
  bool first = true;
  for (const SocketType *socket : visible_sockets(sockets)) {
    if (!first) {
      out += ',';
    }
    first = false;
    append_socket(out, *socket, input);
  }
  out += ']';
}

inline std::string build_nodes_json()
{
  vector<ustring> names = NodeType::type_names();
  std::sort(names.begin(), names.end(), [](const ustring &a, const ustring &b) {
    const char *an = a.c_str();
    const char *bn = b.c_str();
    return std::string_view(an ? an : "") < std::string_view(bn ? bn : "");
  });

  std::string out;
  out.reserve(160 * 1024);
  out += '[';
  bool first_node = true;
  for (const ustring &name : names) {
    const NodeType *type = NodeType::find(name);
    if (type == nullptr || type->type != NodeType::SHADER || type->create == nullptr) {
      continue;
    }

    if (!first_node) {
      out += ',';
    }
    first_node = false;
    out += "{\"name\":";
    const char *type_name = type->name.c_str();
    append_json_string(out, type_name ? std::string_view(type_name) : std::string_view());
    out += ",\"inputs\":";
    append_socket_list(out, type->inputs, true);
    out += ",\"outputs\":";
    append_socket_list(out, type->outputs, false);
    out += '}';
  }
  out += ']';
  return out;
}

inline const std::string &nodes_json()
{
  static const std::string json = build_nodes_json();
  return json;
}

inline const Hash &registry_hash_cached()
{
  static const Hash hash = [] {
    std::string input = "Cycles/02f0899d78e3/SVM/";
    input += nodes_json();
    return digest(input);
  }();
  return hash;
}

} // namespace registry_detail

std::string registry_json()
{
  static const std::string json = [] {
    const std::string &nodes = registry_detail::nodes_json();
    const Hash &hash = registry_detail::registry_hash_cached();
    std::string out;
    out.reserve(nodes.size() + 100);
    out += "{\"registry\":\"";
    out += hex(Bytes(hash.data(), hash.size()));
    out += "\",\"nodes\":";
    out += nodes;
    out += '}';
    return out;
  }();
  return json;
}

Hash registry_hash() { return registry_detail::registry_hash_cached(); }

} // namespace ba
