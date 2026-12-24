#pragma once
#include "bsg_reader.h"

#include <bit>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "scene/osl.h"
#include "scene/scene.h"
#include "scene/shader_graph.h"
#include "scene/shader_nodes.h"
#include "util/path.h"

namespace ba
{

inline ccl::ShaderOutput *unwrap_convert(ccl::ShaderOutput *out)
{
  using namespace ccl;
  while (out && out->parent && out->parent->special_type == SHADER_SPECIAL_TYPE_AUTOCONVERT &&
         !out->parent->inputs.empty() && out->parent->inputs[0]->link)
  {
    out = out->parent->inputs[0]->link;
  }
  return out;
}

// Restore a BAOSL001 marker node (encoded by blend_bridge/osl.rs) into a real
// Cycles OSLNode with all parameter defaults and linked input/output sockets.
inline void restore_osl(ccl::Scene &scene, ccl::ShaderGraph &g, ccl::ShaderNode *marker,
                        Bytes bytes)
{
#ifndef WITH_OSL
  (void)scene;
  (void)g;
  (void)marker;
  (void)bytes;
  throw std::runtime_error("OSL ShaderNodeScript requires ba-cycles-worker built with WITH_CYCLES_OSL");
#else
  using namespace ccl;
  require(scene.shader_manager && scene.shader_manager->use_osl(),
          "OSL ShaderNodeScript requires SHADINGSYSTEM_OSL");
  require(bytes.size() >= 12, "invalid BAOSL001 asset");
  Reader r{bytes.subspan(8)};
  const uint32_t kind = r.u32();
  const std::string name = r.text();
  const std::string filepath = r.text();
  const std::string bytecode_hash = r.text();
  const std::string code = r.text();

  struct Param {
    std::string name;
    uint32_t ty = 0;
    float f = 0.0f;
    int32_t i = 0;
    float3 v = make_float3(0.0f, 0.0f, 0.0f);
    std::string s;
  };
  const uint32_t num_params = r.u32();
  std::vector<Param> params;
  params.reserve(num_params);
  for (uint32_t k = 0; k < num_params; ++k) {
    Param p;
    p.name = r.text();
    p.ty = r.u32();
    switch (p.ty) {
    case 0:
      p.f = r.f32();
      break;
    case 1:
      p.i = std::bit_cast<int32_t>(r.u32());
      break;
    case 2:
    case 3:
    case 4:
    case 5: {
      const float x = r.f32(), y = r.f32(), z = r.f32();
      p.v = make_float3(x, y, z);
      break;
    }
    case 6:
      p.s = r.text();
      break;
    default:
      p.f = r.f32();
      break;
    }
    params.push_back(std::move(p));
  }

  const uint32_t num_linked_num = r.u32();
  std::vector<std::string> linked_num;
  linked_num.reserve(num_linked_num);
  for (uint32_t k = 0; k < num_linked_num; ++k)
    linked_num.push_back(r.text());

  const uint32_t num_linked_cls = r.u32();
  std::vector<std::string> linked_cls;
  linked_cls.reserve(num_linked_cls);
  for (uint32_t k = 0; k < num_linked_cls; ++k)
    linked_cls.push_back(r.text());

  struct OutSpec {
    std::string name;
    uint32_t ty = 0;
  };
  const uint32_t num_outs = r.u32();
  std::vector<OutSpec> outs;
  outs.reserve(num_outs);
  for (uint32_t k = 0; k < num_outs; ++k) {
    OutSpec o;
    o.name = r.text();
    o.ty = r.u32();
    outs.push_back(std::move(o));
  }
  r.end();

  OSLNode *osl = nullptr;
  if (kind == 0) {
    // Embedded .osl source: write to scratch and compile to .oso.
    const std::string tag = hex(digest(code)).substr(0, 24);
    const std::string osl_path = path_user_get("ba_osl_" + tag + ".osl");
    const std::string oso_path = path_user_get("ba_osl_" + tag + ".oso");
    if (!std::filesystem::exists(oso_path)) {
      {
        std::ofstream out(osl_path, std::ios::binary | std::ios::trunc);
        if (!out)
          throw std::runtime_error("failed to stage OSL source for " + name);
        out.write(code.data(), std::streamsize(code.size()));
      }
      if (!OSLManager::osl_compile(osl_path, oso_path))
        throw std::runtime_error("failed to compile OSL shader '" + name + "'");
    }
    osl = OSLShaderManager::osl_node(&g, &scene, oso_path);
  } else if (kind == 1) {
    const std::string h = bytecode_hash.empty() ? hex(digest(code)) : bytecode_hash;
    osl = OSLShaderManager::osl_node(&g, &scene, "", h, code);
  } else if (kind == 2) {
    osl = OSLShaderManager::osl_node(&g, &scene, filepath);
  } else {
    throw std::runtime_error("invalid BAOSL001 kind");
  }
  if (!osl)
    throw std::runtime_error("Cycles failed to load OSL shader '" + name + "'");

  auto find_in = [&](const std::string &sname) -> ShaderInput * {
    for (auto *in : osl->inputs) {
      if (sname == in->socket_type.name.c_str() || sname == in->name().c_str())
        return in;
    }
    return nullptr;
  };
  auto find_out = [&](const std::string &sname) -> ShaderOutput * {
    for (auto *out : osl->outputs) {
      if (sname == out->socket_type.name.c_str() || sname == out->name().c_str())
        return out;
    }
    return nullptr;
  };

  // Apply unlinked parameter defaults.
  for (const auto &p : params) {
    auto *in = find_in(p.name);
    if (!in)
      continue;
    switch (in->type()) {
    case SocketType::FLOAT:
      in->set(p.ty == 1 ? float(p.i) : p.f);
      break;
    case SocketType::INT:
      in->set(p.ty == 1 ? p.i : int(p.f));
      break;
    case SocketType::COLOR:
    case SocketType::VECTOR:
    case SocketType::POINT:
    case SocketType::NORMAL:
      in->set(p.v);
      break;
    case SocketType::STRING:
      osl->set(in->socket_type, ustring(p.s.c_str()));
      break;
    default:
      break;
    }
  }

  // Unwrap linked numeric input chain on marker.Vector.
  ShaderInput *vec_in = marker->input("Vector");
  ShaderOutput *cur_link = vec_in ? unwrap_convert(vec_in->link) : nullptr;
  if (vec_in && vec_in->link)
    g.disconnect(vec_in);
  for (uint32_t k = 0; k < linked_num.size() && cur_link; ++k) {
    ShaderNode *chain = cur_link->parent;
    require(chain && chain->type == MixColorNode::get_node_type(),
            "invalid OSL numeric input adapter chain");
    ShaderInput *a_in = chain->input("A");
    ShaderInput *b_in = chain->input("B");
    ShaderOutput *src = a_in ? unwrap_convert(a_in->link) : nullptr;
    ShaderOutput *next = b_in ? unwrap_convert(b_in->link) : nullptr;
    if (a_in && a_in->link)
      g.disconnect(a_in);
    if (b_in && b_in->link)
      g.disconnect(b_in);
    if (auto *dst = find_in(linked_num[k])) {
      if (src) {
        g.connect(src, dst);
      } else if (a_in) {
        // Folded constant stored directly on adapter.A.
        const float3 c = chain->get_float3(a_in->socket_type);
        if (dst->type() == SocketType::FLOAT)
          dst->set((c.x + c.y + c.z) / 3.0f);
        else if (dst->type() == SocketType::INT)
          dst->set(int(c.x));
        else if (SocketType::is_float3(dst->type()))
          dst->set(c);
      }
    }
    cur_link = next;
  }

  // Collect all output adapters attached to marker.Color and marker.Alpha.
  std::vector<ShaderInput *> adapter_inputs;
  for (const char *port : {"Color", "Alpha"}) {
    if (auto *mout = marker->output(port)) {
      for (auto *in : mout->links)
        adapter_inputs.push_back(in);
    }
  }
  bool unwrapped_closures = false;
  for (ShaderInput *ain : adapter_inputs) {
    ShaderNode *adapter = ain->parent;
    g.disconnect(ain);
    uint32_t out_idx = 0;
    ShaderOutput *adapter_out = nullptr;
    if (adapter->type == MixFloatNode::get_node_type()) {
      out_idx = uint32_t(std::lround(adapter->get_float(adapter->input("Factor")->socket_type)));
      adapter_out = adapter->output("Result");
    } else if (adapter->type == MixColorNode::get_node_type()) {
      out_idx = uint32_t(std::lround(adapter->get_float(adapter->input("Factor")->socket_type)));
      adapter_out = adapter->output("Result");
    } else if (adapter->type == EmissionNode::get_node_type()) {
      out_idx = uint32_t(std::lround(adapter->get_float(adapter->input("Strength")->socket_type)));
      adapter_out = adapter->output("Emission");
      if (!unwrapped_closures && !linked_cls.empty() && adapter_out->links.size() == 1 &&
          adapter_out->links.front()->parent->type == MixClosureNode::get_node_type())
      {
        unwrapped_closures = true;
        for (uint32_t j = 0; j < linked_cls.size(); ++j) {
          if (adapter_out->links.size() != 1)
            break;
          ShaderInput *c1 = adapter_out->links.front();
          ShaderNode *mc = c1->parent;
          if (mc->type != MixClosureNode::get_node_type())
            break;
          ShaderInput *c2 = mc->input("Closure2");
          ShaderOutput *csrc = c2 ? c2->link : nullptr;
          g.disconnect(c1);
          if (c2 && c2->link)
            g.disconnect(c2);
          if (csrc) {
            if (auto *dst = find_in(linked_cls[j]))
              g.connect(csrc, dst);
          }
          adapter_out = mc->output("Closure");
        }
      }
    } else {
      throw std::runtime_error("invalid OSL output adapter node");
    }
    require(out_idx < outs.size(), "OSL output adapter index out of range");
    ShaderOutput *osl_out = find_out(outs[out_idx].name);
    if (!osl_out)
      throw std::runtime_error("missing OSL output socket '" + outs[out_idx].name + "'");
    if (adapter_out) {
      std::vector<ShaderInput *> dests(adapter_out->links.begin(), adapter_out->links.end());
      for (ShaderInput *d : dests) {
        g.disconnect(d);
        g.connect(osl_out, d);
      }
    }
  }
#endif
}

} // namespace ba