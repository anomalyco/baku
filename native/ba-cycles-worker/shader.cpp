#include "bsg_reader.h"
#include "registry.h"
#include "compact.h"
#include "sky.h"
#include "shader_closure.h"

#include "scene/scene.h"
#include "scene/image.h"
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
               const SocketType &s, uint16_t tag, Reader value, const TextureAsset *&asset)
{
  using S = SocketType;
  const auto type = s.type;
  const std::string_view name(s.name.c_str());
  if (tag == 1 && type == S::BOOLEAN) {
    const auto v = value.u8();
    require(v <= 1, "invalid boolean");
    node.set(s, bool(v));
  } else if (tag == 2 && type == S::INT) {
    const auto v = std::bit_cast<int32_t>(value.u32());
    if (name == "samples")
      require(v >= 1, "invalid shader sample count");
    node.set(s, v);
  } else if (tag == 3 && type == S::UINT)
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
    if (store.compact_registry && !store.extended_registry && name == "dimensions")
      require(label != "1D", "unsupported dimensions");
    const ustring key(label.c_str());
    require(s.enum_values && s.enum_values->exists(key), "invalid socket enum");
    node.set(s, (*s.enum_values)[key]);
  } else if (tag == (store.compact_registry ? 7 : 8) && type == S::STRING && name == "colorspace") {
    const auto &space = strings.at(value.u32());
    require(space == "sRGB" || space == "Non-Color" || space == "Linear", "unsupported texture space");
    node.set(s, ustring(space == "Linear" ? "Linear Rec.709" : space.c_str()));
  } else if (tag == 8 && type == S::STRING && name == "attribute" && store.extended_registry) {
    const auto &label = strings.at(value.u32());
    node.set(s, ustring(("ba:" + label).c_str()));
  } else if (tag == 10 && type == S::STRING && (name == "filename" || name == "ies")) {
    asset = &assets.at(value.hash());
    const auto &text = name == "ies" ? asset->ies : asset->path;
    node.set(s, ustring(text.c_str()));
  } else if (tag == 11 && type == S::COLOR_ARRAY && name == "ramp") {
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
  size_t found = 0;
  for (auto &field : compact_inputs.at(type)) {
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
  bool tangent = false;
  bool sky_marker = false;
  enum State { Fresh, Active, Done } state = Fresh;

  // Iterative DFS keeps cycle checks independent of graph depth.
  void visit()
  {
    std::vector<std::pair<Vertex *, size_t>> path{{this, 0}};
    state = Active;
    while (!path.empty()) {
      auto &[node, index] = path.back();
      if (index == node->dependencies.size()) {
        node->state = Done;
        path.pop_back();
        continue;
      }
      auto *dep = node->dependencies[index++];
      require(dep->state != Active, "cyclic shader graph");
      if (dep->state == Fresh) {
        dep->state = Active;
        path.emplace_back(dep, 0);
      }
    }
  }
};
} // namespace

Material shader(Scene &scene, Store &store, Hash graph, const Assets &assets, bool world, Shader *existing)
{
  auto r = store.get(graph, 6);
  const auto fingerprint = r.hash();
  if (store.extended_registry)
    require(hex(fingerprint) == "e06be1790d9436be92fc26302fe35a0bbdd3a102aab35e9ff4afcad1c31523e7" ||
                hex(fingerprint) == "48b687296218cec2c29d3feadd7148124a2d439c710e73d31186fdc1f872add9",
            "extended compact shader registry mismatch");
  else if (store.compact_registry)
    require(hex(fingerprint) == "d51791ef8508e3a4a45f4014baea6a4d97f95c0067e5331d6b3ac9853d3ad5b8",
            "compact shader registry mismatch");
  else
    require(fingerprint == registry_hash(), "shader registry mismatch");
  auto strings = read_strings(store.get(r.hash(), 14));
  const auto count = r.u32(), links = r.u32();
  require(count && links && r.hash() == Hash{},
          "unsupported graph size or options");
  auto g = std::make_unique<ShaderGraph>();
  std::map<uint32_t, Vertex> nodes;
  nodes.emplace(0, Vertex{g->output(), {}, {}});
  bool generated = false, uv = false, has_assets = false;
  DisplacementMethod method = DISPLACE_BUMP;
  bool has_method = false;
  std::vector<std::pair<ShaderNode *, const TextureAsset *>> closures;
  for (uint32_t i = 0; i < count; ++i) {
    const auto id = r.u32();
    require(id > nodes.rbegin()->first, "shader node IDs not increasing");
    auto name = strings.at(r.u32());
    if (name == "bsdf_toon")
      name = "toon_bsdf";
    static const std::set<std::string> supported = {
        "principled_bsdf", "noise_texture", "rgb_ramp",   "bump",
        "image_texture",   "emission",      "mix",        "mix_color",
        "mix_float",       "mix_vector",    "mix_closure"};
    require(store.extended_registry ? compact_inputs.contains(name) && (world || name != "background_shader")
                                    : (world ? name == "background_shader" : supported.contains(name)),
            "unsupported shader node");
    const NodeType *type = NodeType::find(ustring(name.c_str()));
    require(type && type->type == NodeType::SHADER && type->create, "missing Cycles node type");
    auto &v = nodes.emplace(id, Vertex{g->create_node(type), {}, {}}).first->second;
    const TextureAsset *asset = nullptr;
    const auto params = r.u32();
    const bool displacement = name == "displacement" || name == "vector_displacement";
    require(params <= type->inputs.size() + displacement, "too many shader parameters");
    uint32_t last = 0;
    for (uint32_t j = 0; j < params; ++j) {
      const auto sid = r.u32();
      require(!j || sid > last, "unordered shader parameters");
      last = sid;
      auto socket = input_name(store.compact_registry, strings.at(sid));
      const auto tag = r.u16();
      require(!r.u16(), "unsupported socket flags");
      Reader value{r.take(r.u32())};
      // The material owns this setting in Cycles. Carry it as an optional
      // enum on one displacement node in the compact graph.
      if (store.extended_registry && displacement && socket == "displacement_method") {
        require(!has_method && tag == 7, "invalid displacement method");
        const auto &mode = strings.at(value.u32());
        value.end();
        require(mode == "bump" || mode == "true" || mode == "both", "invalid displacement method");
        method = mode == "both" ? DISPLACE_BOTH : mode == "true" ? DISPLACE_TRUE : DISPLACE_BUMP;
        has_method = true;
        continue;
      }
      const auto *input = type->find_input(ustring(socket.c_str()));
      require(input && external(*input), "unknown or internal socket");
      parameter(store, strings, assets, *v.node, *input, tag, value, asset);
      require(v.assigned.insert(strings.at(sid)).second, "duplicate socket");
    }
    if (!store.compact_registry && name == "rgb_ramp")
      require(v.assigned.contains("ramp") && v.assigned.contains("ramp_alpha"), "incomplete ramp");
    if (name == "image_texture" || name == "environment_texture") {
      require(v.assigned.contains("filename") && v.assigned.contains("colorspace"),
              "missing texture");
      require(asset != nullptr, "missing texture asset");
      if (asset->alpha) {
        const auto alpha = asset->alpha == 2 ? IMAGE_ALPHA_CHANNEL_PACKED : IMAGE_ALPHA_IGNORE;
        if (name == "image_texture")
          static_cast<ImageTextureNode *>(v.node)->set_alpha_type(alpha);
        else
          static_cast<EnvironmentTextureNode *>(v.node)->set_alpha_type(alpha);
      }
      if (!asset->tiles.empty()) {
        require(name == "image_texture", "UDIM requires an image texture");
        ccl::array<int> tiles;
        for (int tile : asset->tiles)
          tiles.push_back_slow(tile);
        // Background-mode Cycles otherwise culls tiles from the first
        // revision's UVs. Live geometry can change without a shader rebuild.
        auto *image = static_cast<ImageTextureNode *>(v.node);
        image->set_tiles(tiles);
        image->handle = scene.image_manager->add_image(asset->path, image->image_params(),
                                                       image->get_tiles());
      }
      if (!asset->closure.empty() || !asset->curve.empty()) {
        require(name == "environment_texture" && store.extended_registry, "invalid closure marker");
        closures.emplace_back(v.node, asset);
      }
      if (!asset->sky.empty()) {
        require(name == "environment_texture" && store.extended_registry,
                "unsupported procedural sky");
        // Replace before resolving links; the only shared sockets are
        // Vector and Color. The unlinked file node is pruned by Cycles.
        v.node = sky_node(*g, asset->sky);
        v.sky_marker = true;
      }
      has_assets = true;
    }
  }

  std::pair<uint32_t, uint32_t> previous{};
  for (uint32_t i = 0; i < links; ++i) {
    const auto src = r.u32(), output = r.u32(), dst = r.u32(), input = r.u32();
    require(src && (!i || std::pair{dst, input} > previous), "invalid link order");
    previous = {dst, input};
    auto &a = nodes.at(src), &b = nodes.at(dst);
    const auto &name = strings.at(input);
    const auto socket = input_name(store.compact_registry, name);
    require((dst || name == "surface" || (!world && store.extended_registry && name == "displacement")) && b.assigned.insert(name).second,
            "unsupported output or duplicate input");
    ShaderOutput *out = nullptr;
    ShaderInput *in = nullptr;
    std::string_view output_name = strings.at(output);
    if (std::string_view(a.node->type->name.c_str()) == "hair_info") {
      if (output_name == "length")
        output_name = "size";
      if (output_name == "random")
        output_name = "index";
    }
    for (auto *s : a.node->outputs)
      if (output_name == s->socket_type.name.c_str())
        out = s;
    for (auto *s : b.node->inputs)
      if (socket == s->socket_type.name.c_str() && external(s->socket_type))
        in = s;
    auto numeric = [](auto t) { return t == SocketType::FLOAT || t == SocketType::INT || SocketType::is_float3(t); };
    require(out && in && (out->type() == in->type() ||
                          (store.extended_registry && numeric(out->type()) && numeric(in->type()))),
            "incompatible shader sockets");
    const std::string_view source_type(a.node->type->name.c_str());
    if (source_type == "geometry")
      require(strings.at(output) != "pointiness" && strings.at(output) != "random_per_island",
              "unsupported geometry output");
    if (source_type == "texture_coordinate") {
      generated |= strings.at(output) == "generated";
      uv |= strings.at(output) == "UV";
    }
    generated |= source_type == "geometry" && strings.at(output) == "tangent";
    // ShaderGraph::connect inserts the same ConvertNode used by Blender.
    g->connect(out, in);
    require(in->link != nullptr, "Cycles refused shader link");
    b.tangent |= socket == "anisotropic" || socket == "anisotropy";
    b.dependencies.push_back(&a);
  }
  r.end();
  nodes.at(0).visit();
  for (auto &[id, v] : nodes) {
    require(v.state == Vertex::Done, "unreachable shader node");
    const std::string_view ty(v.node->type->name.c_str());
    // A constant is an assignment, but Cycles still binds automatic
    // coordinates unless an actual upstream node is connected.
    const auto linked = [&](std::string_view socket) {
      return std::any_of(v.node->inputs.begin(), v.node->inputs.end(), [&](const auto *in) {
        return in->link && socket == in->socket_type.name.c_str();
      });
    };
    if (!linked("vector")) {
      uv |= ty == "image_texture";
      generated |= (!world && ty == "sky_texture") || ty == "noise_texture" || ty == "voronoi_texture" || ty == "wave_texture" ||
                   ty == "brick_texture" || ty == "gradient_texture" || ty == "checker_texture" ||
                   ty == "white_noise_texture";
    }
    if (!linked("tangent") &&
        (ty == "principled_bsdf" || ty == "glossy_bsdf" || ty == "glass_bsdf")) {
      const auto *socket = v.node->type->find_input(
          ustring(ty == "principled_bsdf" ? "anisotropic" : "anisotropy"));
      generated |= v.tangent || (socket && v.node->get_float(*socket) != 0.0f);
    }
    if (store.compact_registry && id)
      check_compact(v.sky_marker ? "environment_texture" : v.node->type->name.c_str(),
                    v.assigned);
  }
  Hash volume_marker{};
  for (auto [marker, asset] : closures) {
    if (!asset->curve.empty()) {
      restore_curve(*g, marker, asset->curve);
    } else if (restore_closure(*g, marker, asset->closure)) {
      volume_marker = asset->volume_binding == Hash{} ? graph : asset->volume_binding;
    }
  }
  finalize_volume(*g);
  const bool displaced = method != DISPLACE_BUMP && g->output()->input("Displacement")->link;
  auto *result = existing ? existing : scene.create_node<Shader>();
  result->set_displacement_method(method);
  result->set_graph(std::move(g));
  result->tag_update(&scene);
  return {result, generated, uv, has_assets, volume_marker, displaced};
}
} // namespace ba
