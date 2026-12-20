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
      require(v >= 1 && v <= 128, "invalid shader sample count");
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
    require(label.size() <= 255, "invalid attribute name");
    node.set(s, ustring(("ba:" + label).c_str()));
  } else if (tag == 10 && type == S::STRING && name == "filename") {
    asset = &assets.at(value.hash());
    node.set(s, ustring(asset->path.c_str()));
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
  struct Edge {
    Vertex *source;
    bool height;
  };
  std::vector<Edge> dependencies;
  int depth = 0;
  size_t extra = 0;
  bool tangent = false;

  size_t subtree_cost(std::set<const Vertex *> &seen) const
  {
    if (!seen.insert(this).second)
      return 0;
    // Include possible ConvertNodes on input links. Cycles clones each
    // unique ancestor only once per tap, even across diamond-shaped DAGs.
    size_t cost = 1 + dependencies.size() + extra;
    for (const auto &edge : dependencies)
      cost += edge.source->subtree_cost(seen);
    return cost;
  }

  int visit(int level)
  {
    require(level <= 64 && depth >= 0, "deep or cyclic shader graph");
    if (!depth) {
      depth = -1;
      int longest = 0;
      for (auto [dep, height] : dependencies) {
        longest = std::max(longest, dep->visit(level + 1));
        if (height) {
          std::set<const Vertex *> seen;
          extra = 2 * (1 + dep->subtree_cost(seen));
          require(extra <= 16384, "shader bump expansion exceeded");
        }
      }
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
  if (store.extended_registry)
    require(hex(fingerprint) == "48b687296218cec2c29d3feadd7148124a2d439c710e73d31186fdc1f872add9",
            "extended compact shader registry mismatch");
  else if (store.compact_registry)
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
  bool generated = false, uv = false, has_assets = false;
  unsigned skies = 0;
  std::vector<std::pair<ShaderNode *, const TextureAsset *>> closures;
  for (uint32_t i = 0; i < count; ++i) {
    const auto id = r.u32();
    require(id > nodes.rbegin()->first, "shader node IDs not increasing");
    const auto &name = strings.at(r.u32());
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
      parameter(store, strings, assets, *v.node, *input, tag, {r.take(r.u32())}, asset);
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
        require(world && name == "environment_texture" && store.extended_registry && ++skies <= 4,
                "unsupported procedural sky");
        // Replace before resolving links; the only shared sockets are
        // Vector and Color. The unlinked file node is pruned by Cycles.
        v.node = sky_node(*g, asset->sky);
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
    require((dst || name == "surface") && b.assigned.insert(name).second,
            "unsupported output or duplicate input");
    ShaderOutput *out = nullptr;
    ShaderInput *in = nullptr;
    for (auto *s : a.node->outputs)
      if (strings.at(output) == s->socket_type.name.c_str())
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
    b.dependencies.push_back({&a, socket == "height" &&
                                     std::string_view(b.node->type->name.c_str()) == "bump"});
  }
  r.end();
  nodes.at(0).visit(0);
  size_t expanded = count + links;
  for (auto &[id, v] : nodes) {
    require(v.depth > 0, "unreachable shader node");
    expanded += v.extra;
    require(expanded <= 16384, "shader bump expansion exceeded");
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
      generated |= ty == "noise_texture" || ty == "voronoi_texture" || ty == "wave_texture" ||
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
      check_compact(ty == "sky_texture" ? "environment_texture" : v.node->type->name.c_str(),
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
  auto *result = existing ? existing : scene.create_node<Shader>();
  result->set_graph(std::move(g));
  result->tag_update(&scene);
  return {result, generated, uv, has_assets, volume_marker};
}
} // namespace ba
