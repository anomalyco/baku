#pragma once
#include "bsg_reader.h"

#include "scene/shader_graph.h"
#include "scene/shader_nodes.h"

namespace ba
{
// Resolve only the bounded set of Blender closures encoded by shader_closure.rs.
// The compact graph (including its typed links and expansion bound) has already
// been validated. Each marker must feed exactly one emission adapter.
inline bool restore_closure(ccl::ShaderGraph &g, ccl::ShaderNode *marker, Bytes bytes)
{
  using namespace ccl;
  auto *out = marker->output("Color");
  require(out->links.size() == 1 && marker->output("Alpha")->links.empty(),
          "invalid closure marker outputs");
  auto *adapter = out->links.front()->parent;
  require(adapter->type == EmissionNode::get_node_type() &&
              adapter->input("Color") == out->links.front(),
          "invalid closure adapter");
  Reader r{bytes.subspan(8)};
  auto scalar = [&]() {
    const float f = r.f32();
    require(std::abs(f) <= 1e10f, "closure parameter out of bounds");
    return f;
  };
  auto color = [&]() {
    const float x = scalar(), y = scalar(), z = scalar();
    return make_float3(x, y, z);
  };
  auto attribute = [&]() {
    const auto name = r.text();
    return ustring(name.c_str());
  };
  const auto kind = r.u32();
  const auto base = color();
  ShaderNode *node = nullptr;
  if (kind == 1) {
    node = g.create_node<AbsorptionVolumeNode>();
  } else if (kind == 2) {
    auto *s = g.create_node<ScatterVolumeNode>();
    s->set_anisotropy(scalar());
    s->set_IOR(scalar());
    s->set_backscatter(scalar());
    s->set_alpha(scalar());
    s->set_diameter(scalar());
    constexpr ClosureType phases[] = {CLOSURE_VOLUME_HENYEY_GREENSTEIN_ID,
                                      CLOSURE_VOLUME_FOURNIER_FORAND_ID,
                                      CLOSURE_VOLUME_DRAINE_ID, CLOSURE_VOLUME_RAYLEIGH_ID,
                                      CLOSURE_VOLUME_MIE_ID};
    const auto phase = r.u32();
    require(phase < std::size(phases), "invalid scattering phase");
    s->set_phase(phases[phase]);
    node = s;
  } else if (kind == 3) {
    auto *v = g.create_node<PrincipledVolumeNode>();
    v->set_anisotropy(scalar());
    v->set_emission_strength(scalar());
    v->set_blackbody_intensity(scalar());
    v->set_temperature(scalar());
    v->set_absorption_color(color());
    v->set_emission_color(color());
    v->set_blackbody_tint(color());
    v->set_density_attribute(attribute());
    v->set_color_attribute(attribute());
    v->set_temperature_attribute(attribute());
    node = v;
  } else if (kind == 4) {
    auto *h = g.create_node<PrincipledHairBsdfNode>();
    h->set_melanin(scalar());
    h->set_melanin_redness(scalar());
    h->set_aspect_ratio(scalar());
    h->set_offset(scalar());
    h->set_radial_roughness(scalar());
    h->set_coat(scalar());
    h->set_ior(scalar());
    h->set_random_roughness(scalar());
    h->set_random_color(scalar());
    h->set_R(scalar());
    h->set_TT(scalar());
    h->set_TRT(scalar());
    h->set_tint(color());
    h->set_absorption_coefficient(color());
    const auto model = r.u32(), mode = r.u32();
    require(model < NODE_PRINCIPLED_HAIR_MODEL_NUM && mode < NODE_PRINCIPLED_HAIR_PARAMETRIZATION_NUM,
            "invalid hair model");
    h->set_model(NodePrincipledHairModel(model));
    h->set_parametrization(NodePrincipledHairParametrization(mode));
    node = h;
  } else if (kind == 6) {
    auto *hair = g.create_node<HairBsdfNode>();
    hair->set_offset(scalar());
    hair->set_roughness_v(scalar());
    const auto component = r.u32();
    require(component <= 1, "invalid hair component");
    hair->set_component(component ? CLOSURE_BSDF_HAIR_TRANSMISSION_ID : CLOSURE_BSDF_HAIR_REFLECTION_ID);
    node = hair;
  } else {
    require(kind == 5, "invalid closure type");
    auto *s = g.create_node<SheenBsdfNode>();
    const auto distribution = r.u32();
    require(distribution <= 1, "invalid sheen distribution");
    s->set_distribution(distribution ? CLOSURE_BSDF_SHEEN_ID : CLOSURE_BSDF_ASHIKHMIN_VELVET_ID);
    node = s;
  }
  r.end();
  const bool volume = kind <= 3;
  node->input("Color")->set(base);
  if (auto *input = marker->input("Vector"); input->link) {
    auto *source = input->link;
    g.disconnect(input);
    g.connect(source, node->input("Color"));
  }
  g.relink(adapter->input("Strength"), node->input(volume ? "Density" : kind == 6 ? "RoughnessU" : "Roughness"));
  auto *emission = adapter->output("Emission");
  g.disconnect(adapter->input("Color"));
  if (!volume) {
    g.relink(emission, node->output("BSDF"));
    return false;
  }
  require(emission->links.size() == 1, "invalid volume closure output");
  auto *dest = emission->links.front();
  g.disconnect(dest);
  g.connect(node->output("Volume"), dest);
  return true;
}

inline bool volume_closure_tree(ccl::ShaderNode *node);

inline bool volume_closure_input(ccl::ShaderInput *input)
{
  return input && input->link && volume_closure_tree(input->link->parent);
}

inline bool volume_closure_tree(ccl::ShaderNode *node)
{
  using namespace ccl;
  if (node->type == AbsorptionVolumeNode::get_node_type() ||
      node->type == ScatterVolumeNode::get_node_type() ||
      node->type == PrincipledVolumeNode::get_node_type()) {
    return true;
  }
  if (node->type == AddClosureNode::get_node_type() ||
      node->type == MixClosureNode::get_node_type()) {
    return volume_closure_input(node->input("Closure1")) &&
           volume_closure_input(node->input("Closure2"));
  }
  return false;
}

inline void finalize_volume(ccl::ShaderGraph &g)
{
  using namespace ccl;
  auto *surface = g.output()->input("Surface");
  auto *boundary = g.output()->input("Volume");
  if (!surface->link || boundary->link)
    return;
  auto *top = surface->link->parent;
  if (volume_closure_tree(top)) {
    auto *source = surface->link;
    g.disconnect(surface);
    g.connect(source, boundary);
    return;
  }
  if (top->type == AddClosureNode::get_node_type() &&
      volume_closure_input(top->input("Closure2")) && top->input("Closure1")->link) {
    auto *source = top->input("Closure1")->link;
    auto *volume = top->input("Closure2")->link;
    g.disconnect(surface);
    g.disconnect(top->input("Closure1"));
    g.disconnect(top->input("Closure2"));
    g.connect(source, surface);
    g.connect(volume, boundary);
  }
}

// The auxiliary texture links only to Mix.B. Mix.A and Factor retain
// ordinary constants and graph links, including nested curve instances.
inline void restore_curve(ccl::ShaderGraph &g, ccl::ShaderNode *marker, Bytes bytes)
{
  using namespace ccl;
  Reader r{bytes.subspan(8)};
  const auto kind = r.u32(), extend = r.u32();
  const float lo = r.f32(), hi = r.f32();
  require(kind <= 2 && extend <= 1 && std::abs(lo) <= 1e6f && std::abs(hi) <= 1e6f &&
              hi - lo >= 1e-6f, "invalid shader curve");
  auto *out = marker->output(kind == 2 ? "Alpha" : "Color");
  require(out->links.size() == 1 && marker->output(kind == 2 ? "Color" : "Alpha")->links.empty() &&
              !marker->input("Vector")->link, "invalid curve marker");
  auto *mix = out->links.front()->parent;
  require(mix->type == (kind == 2 ? MixFloatNode::get_node_type() : MixColorNode::get_node_type()) &&
              mix->input("B") == out->links.front(), "invalid curve inputs");
  auto sample = [&]() {
    const float x = r.f32();
    require(std::abs(x) <= 1e10f, "invalid curve value");
    return x;
  };
  ShaderNode *node = nullptr;
  const char *socket = kind == 0 ? "Color" : kind == 1 ? "Vector" : "Value";
  if (kind == 2) {
    auto *f = g.create_node<FloatCurveNode>();
    array<float> values(257);
    for (int i = 0; i <= 256; ++i)
      values[i] = sample();
    f->set_curve(values);
    f->set_min_x(lo);
    f->set_max_x(hi);
    f->set_extrapolate(extend);
    node = f;
  } else {
    CurvesNode *c;
    if (kind == 0)
      c = g.create_node<RGBCurvesNode>();
    else
      c = g.create_node<VectorCurvesNode>();
    array<packed_float3> values(257);
    for (int i = 0; i <= 256; ++i) {
      const float x = sample(), y = sample(), z = sample();
      values[i] = make_float3(x, y, z);
    }
    c->set_curves(values);
    c->set_min_x(lo);
    c->set_max_x(hi);
    c->set_extrapolate(extend);
    node = c;
  }
  r.end();
  g.disconnect(mix->input("B"));
  g.relink(mix->input("Factor"), node->input(kind == 2 ? "Factor" : "Fac"));
  if (kind == 1) {
    auto *input = mix->input("A");
    if (auto *source = input->link) {
      g.disconnect(input);
      g.connect(source, node->input(socket));
    } else {
      node->input(socket)->set(mix->get_float3(input->socket_type));
    }
  } else {
    g.relink(mix->input("A"), node->input(socket));
  }
  g.relink(mix->output("Result"), node->output(socket));
}
} // namespace ba
