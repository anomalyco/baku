#include "bsg_reader.h"
#include "registry.h"

#include "scene/scene.h"
#include "scene/shader.h"
#include "scene/shader_graph.h"
#include "scene/shader_nodes.h"

#include <algorithm>
#include <bit>
#include <set>

namespace ba
{
using namespace ccl;

namespace
{
using Strings = std::vector<std::string>;

Strings read_strings(Reader r)
{
  Strings strings;
  const auto count = r.u32();
  require(count <= 4096, "oversize shader string table");
  for (uint32_t i = 0; i < count; ++i) {
    auto str = r.text();
    require(!str.empty() && (i == 0 || str > strings.back()), "invalid shader strings");
    strings.push_back(std::move(str));
  }
  r.end();
  return strings;
}

float3 triple(Reader &r)
{
  const float x = r.f32(), y = r.f32(), z = r.f32();
  return make_float3(x, y, z);
}

bool external(const SocketType &s)
{
  const std::string_view name(s.name.c_str());
  return !(s.flags & SocketType::INTERNAL) && !name.starts_with("sample_") && name != "animated" &&
         name != "tiles";
}

void parameter(Store &store, const Strings &strings, const Assets &assets, ShaderNode &node,
               const SocketType &s, uint16_t tag, Reader value)
{
  using S = SocketType;
  const auto type = s.type;
  const std::string_view name(s.name.c_str());
  if (tag == 1 && type == S::BOOLEAN) {
    const auto v = value.u8();
    require(v <= 1, "invalid boolean");
    node.set(s, bool(v));
  } else if (tag == 2 && type == S::INT)
    node.set(s, std::bit_cast<int32_t>(value.u32()));
  else if (tag == 3 && type == S::UINT)
    node.set(s, value.u32());
  else if (tag == 4 && type == S::FLOAT)
    node.set(s, value.f32());
  else if (tag == 5 && type == S::POINT2) {
    const float x = value.f32(), y = value.f32();
    node.set(s, make_float2(x, y));
  } else if (tag == 6 && S::is_float3(type))
    node.set(s, triple(value));
  else if (tag == 7 && type == S::ENUM) {
    auto label = strings.at(value.u32());
    if (store.compact_registry && name == "alpha_type") {
      require(label == "auto" || label == "straight" || label == "premul", "invalid alpha mode");
      if (label != "auto")
        label = label == "straight" ? "unassociated" : "associated";
    }
    if (store.compact_registry && name == "dimensions")
      require(label != "1D", "unsupported dimensions");
    const ustring key(label.c_str());
    require(s.enum_values && s.enum_values->exists(key), "invalid socket enum");
    node.set(s, (*s.enum_values)[key]);
  } else if (tag == (store.compact_registry ? 7 : 8) && type == S::STRING && name == "colorspace") {
    const auto &space = strings.at(value.u32());
    require(space == "sRGB" || space == "Non-Color", "unsupported texture space");
    node.set(s, ustring(space.c_str()));
  } else if (tag == 10 && type == S::STRING && name == "filename")
    node.set(s, ustring(assets.at(value.hash()).c_str()));
  else if (tag == 11 && type == S::COLOR_ARRAY && name == "ramp") {
    auto data = store.stream(value.hash(), store.compact_registry ? 8 : 7, 257);
    ccl::array<packed_float3> lut(257);
    ccl::array<float> alpha(257);
    for (int i = 0; i <= 256; ++i) {
      lut[i] = triple(data);
      if (store.compact_registry)
        alpha[i] = data.f32();
    }
    if (store.compact_registry) {
      auto *socket = node.type->find_input(ustring("ramp_alpha"));
      require(socket && socket->type == S::FLOAT_ARRAY, "missing ramp alpha socket");
      node.set(*socket, alpha);
    }
    node.set(s, lut);
  } else if (tag == 11 && type == S::FLOAT_ARRAY && name == "ramp_alpha") {
    auto data = store.stream(value.hash(), 5, 257);
    ccl::array<float> alpha(257);
    for (int i = 0; i <= 256; ++i)
      alpha[i] = data.f32();
    node.set(s, alpha);
  } else if (tag == 12 && type == S::UINT64)
    node.set(s, value.u64());
  else
    throw std::runtime_error("unsupported shader parameter: " + std::string(name));
  value.end();
}

// The portable graph registry declares fewer inputs than the Cycles
// registry. '*' denotes a required value or connection, checked after linking.
void check_compact(const std::string &type, const std::set<std::string> &assigned)
{
  static const std::map<std::string, std::vector<std::string>> inputs{
      {"principled_bsdf",
       {"*base_color", "*alpha", "*metallic", "*coat", "*transmission", "*emission_color",
        "*emission_strength", "*roughness", "*ior", "normal"}},
      {"noise_texture", {"*scale", "*detail", "*dimensions", "roughness", "vector"}},
      {"rgb_ramp", {"*fac", "*color_ramp", "interpolate"}},
      {"bump", {"*height", "*strength", "normal"}},
      {"image_texture", {"*filename", "*alpha_type", "*colorspace", "vector"}},
      {"background_shader", {"*color", "*strength"}}};
  size_t found = 0;
  for (auto &field : inputs.at(type)) {
    bool required = field[0] == '*';
    bool present = assigned.contains(field.substr(required ? 1 : 0));
    require(!required || present, "missing required shader input");
    found += present;
  }
  require(found == assigned.size(), "unknown compact shader input");
}

std::string input_name(bool compact, std::string name)
{
  if (compact) {
    if (name == "coat" || name == "transmission")
      return name + "_weight";
    if (name == "color_ramp")
      return "ramp";
  }
  return name;
}

struct Vertex {
  ShaderNode *node;
  std::set<std::string> assigned;
  std::vector<Vertex *> dependencies;
  int depth = 0;

  int visit(int level)
  {
    require(level <= 64 && depth >= 0, "deep or cyclic shader graph");
    if (!depth) {
      depth = -1;
      int longest = 0;
      for (auto *dep : dependencies)
        longest = std::max(longest, dep->visit(level + 1));
      depth = longest + 1;
    }
    require(depth + level <= 65, "shader graph depth exceeded");
    return depth;
  }
};
} // namespace

Material shader(Scene &scene, Store &store, Hash graph, const Assets &assets, bool world, Shader *existing)
{
  auto r = store.get(graph, 6);
  const auto fingerprint = r.hash();
  if (store.compact_registry)
    require(hex(fingerprint) == "d51791ef8508e3a4a45f4014baea6a4d97f95c0067e5331d6b3ac9853d3ad5b8",
            "compact shader registry mismatch");
  else
    require(fingerprint == registry_hash(), "shader registry mismatch");
  auto strings = read_strings(store.get(r.hash(), 14));
  const auto count = r.u32(), links = r.u32();
  require(count && count <= 64 && links && links <= 128 && r.hash() == Hash{},
          "unsupported graph size or options");
  auto g = std::make_unique<ShaderGraph>();
  std::map<uint32_t, Vertex> nodes;
  nodes.emplace(0, Vertex{g->output(), {}, {}});
  bool generated = false, uv = false;
  int bumps = 0;
  for (uint32_t i = 0; i < count; ++i) {
    const auto id = r.u32();
    require(id > nodes.rbegin()->first, "shader node IDs not increasing");
    const auto &name = strings.at(r.u32());
    static const std::set<std::string> supported = {
        "principled_bsdf", "noise_texture", "rgb_ramp",   "bump",
        "image_texture",   "emission",      "mix",        "mix_color",
        "mix_float",       "mix_vector",    "mix_closure"};
    require(world ? name == "background_shader" : supported.contains(name),
            "unsupported shader node");
    const NodeType *type = NodeType::find(ustring(name.c_str()));
    require(type && type->type == NodeType::SHADER && type->create, "missing Cycles node type");
    auto &v = nodes.emplace(id, Vertex{g->create_node(type), {}, {}}).first->second;
    const auto params = r.u32();
    require(params <= type->inputs.size(), "too many shader parameters");
    uint32_t last = 0;
    for (uint32_t j = 0; j < params; ++j) {
      const auto sid = r.u32();
      require(!j || sid > last, "unordered shader parameters");
      last = sid;
      auto socket = input_name(store.compact_registry, strings.at(sid));
      const auto *input = type->find_input(ustring(socket.c_str()));
      require(input && external(*input), "unknown or internal socket");
      const auto tag = r.u16();
      require(!r.u16(), "unsupported socket flags");
      parameter(store, strings, assets, *v.node, *input, tag, {r.take(r.u32())});
      require(v.assigned.insert(strings.at(sid)).second, "duplicate socket");
    }
    if (!store.compact_registry && name == "rgb_ramp")
      require(v.assigned.contains("ramp") && v.assigned.contains("ramp_alpha"), "incomplete ramp");
    if (name == "image_texture") {
      require(v.assigned.contains("filename") && v.assigned.contains("colorspace"),
              "missing texture");
      uv = true;
    }
    if (name == "noise_texture")
      generated = true;
    if (name == "bump")
      require(++bumps == 1, "multiple bump operations unsupported");
  }

  std::pair<uint32_t, uint32_t> previous{};
  for (uint32_t i = 0; i < links; ++i) {
    const auto src = r.u32(), output = r.u32(), dst = r.u32(), input = r.u32();
    require(src && (!i || std::pair{dst, input} > previous), "invalid link order");
    previous = {dst, input};
    auto &a = nodes.at(src), &b = nodes.at(dst);
    const auto &name = strings.at(input);
    require((dst || name == "surface") && b.assigned.insert(name).second,
            "unsupported output or duplicate input");
    ShaderOutput *out = nullptr;
    ShaderInput *in = nullptr;
    for (auto *s : a.node->outputs)
      if (strings.at(output) == s->socket_type.name.c_str())
        out = s;
    for (auto *s : b.node->inputs)
      if (input_name(store.compact_registry, name) == s->socket_type.name.c_str() &&
          external(s->socket_type))
        in = s;
    require(out && in && out->type() == in->type(), "incompatible shader sockets");
    g->connect(out, in);
    require(in->link == out, "Cycles refused shader link");
    b.dependencies.push_back(&a);
  }
  r.end();
  nodes.at(0).visit(0);
  for (auto &[id, v] : nodes) {
    require(v.depth > 0, "unreachable shader node");
    if (store.compact_registry && id)
      check_compact(v.node->type->name.c_str(), v.assigned);
  }
  auto *result = existing ? existing : scene.create_node<Shader>();
  result->set_graph(std::move(g));
  result->tag_update(&scene);
  return {result, generated, uv};
}
} // namespace ba
