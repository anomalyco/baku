#include "external.h"
#include <climits>
#include "bsg_reader.h"
#include "device/ba_external.h"
#include "device/graphics_interop.h"
#include "device/queue.h"
#include "scene/mesh.h"
#include "scene/scene.h"
#include "session/display_driver.h"
#include "session/session.h"
#include <json.hpp>

#ifdef __linux__
#  include "readback.h"
#  include "timeline.h"
#  include <charconv>
#  include <dlfcn.h>
#  include <optional>
#endif

namespace ba
{
using namespace ccl;
#ifdef __APPLE__
std::shared_ptr<void> metal_buffer(ccl::Device *, int, uint64_t, uint64_t);
#endif
struct ExternalLease::Impl {
#if defined(__linux__) || defined(__APPLE__)
  std::shared_ptr<void> owner;
  std::unique_ptr<DeviceQueue> queue;
  std::unique_ptr<DeviceGraphicsInterop> interop;
#  ifdef __linux__
  std::optional<ReadbackAudit> audit;
#  endif
  uint64_t readback() const
  {
#  ifdef __linux__
    return audit->total();
#  else
    // Shared Metal memory is never mapped into a host-side vertex array.
    return 0;
#  endif
  }
  ~Impl()
  {
    if (ba_frame.src) {
#  ifdef __APPLE__
      ba_metal_finish(queue->device, interop);
#  else
      interop->unmap();
#  endif
    }
    ba_frame = {};
  }
#endif
};

ExternalLease::ExternalLease() = default;
ExternalLease::~ExternalLease() = default;

#ifdef __linux__
// CUDA timeline semaphore FD ABI. CUEW 5.3 doesn't declare these three
// functions; use the driver already opened by the OptiX device.
static thread_local uint64_t timeline_value;
static int acquire(int fence)
{
  void *driver = dlopen("libcuda.so.1", RTLD_NOW | RTLD_NOLOAD);
  if (!driver)
    return 0;
  struct Handle {
    unsigned type;
    uint64_t handle[2];
    unsigned flags, reserved[16];
  } desc{9, {0, 0}, 0, {}};
  using Import = int (*)(void **, const Handle *);
  using Wait = int (*)(void *const *, const uint64_t *, unsigned, CUstream);
  using Destroy = int (*)(void *);
  auto load = reinterpret_cast<Import>(dlsym(driver, "cuImportExternalSemaphore"));
  auto wait = reinterpret_cast<Wait>(dlsym(driver, "cuWaitExternalSemaphoresAsync"));
  auto destroy = reinterpret_cast<Destroy>(dlsym(driver, "cuDestroyExternalSemaphore"));
  bool ok = false;
  if (load && wait && destroy) {
    const int fd = fcntl(fence, F_DUPFD_CLOEXEC, 3);
    desc.handle[0] = fd;
    void *semaphore = nullptr;
    if (fd >= 0 && !load(&semaphore, &desc)) {
      const uint64_t params[32] = {timeline_value};
      ok = !wait(&semaphore, params, 1, nullptr) && !cuStreamSynchronize(nullptr);
      ok = !destroy(semaphore) && ok;
    } else if (fd >= 0) {
      close(fd);
    }
  }
  dlclose(driver);
  return ok;
}
#endif

void ExternalLease::attach(Session &session, ccl::Mesh *mesh, const std::string &json)
{
#if defined(__linux__) || defined(__APPLE__)
  auto *device = session.device.get();
#  ifdef __APPLE__
  require(device && device->info.type == DEVICE_METAL, "lease requires Metal");
#  else
  require(device && device->info.type == DEVICE_OPTIX, "lease requires OptiX");
#  endif
  require(!impl && !ba_frame.geom && session.scene->need_motion() == Scene::MOTION_NONE,
          "incompatible mesh lease");
  const auto j = nlohmann::json::parse(json);
  auto number = [&](const char *key, uint64_t max) {
    const auto &v = j.at(key);
    require(v.is_number_unsigned() && v.get<uint64_t>() <= max, "invalid lease integer");
    return v.get<uint64_t>();
  };
  BaExternal input{};
  input.version = 1;
  const int memory = number("memory_fd", INT_MAX);
  input.count = number("vertices", INT_MAX);
  input.triangles = number("triangles", INT_MAX / 3);
  input.bytes = number("bytes", 1ull << 32);
  require(input.count == mesh->num_verts() && input.triangles == mesh->num_triangles() &&
              input.bytes >= uint64_t(input.count) * 16 + uint64_t(input.triangles) * 12,
          "wrong lease size or topology");
  const uint64_t value = number("value", UINT64_MAX);
  require(value, "invalid lease fence");
  impl = std::make_unique<Impl>();
#  ifdef __APPLE__
  require(value == 1, "invalid Metal release value");
  input.backend = 1;
  impl->owner = metal_buffer(device, memory, input.bytes, number("registry_id", UINT64_MAX));
  input.handle = reinterpret_cast<int64_t>(impl->owner.get());
#  else
  input.backend = 2;
  input.handle = memory;
  input.fence = number("semaphore_fd", INT_MAX);
  input.wait = acquire;
  auto id = j.at("uuid").get<std::string>();
  require(id.size() == 32, "invalid device UUID");
  for (size_t i = 0; i < 16; i++) {
    auto *p = id.data() + 2 * i;
    auto result = std::from_chars(p, p + 2, input.device_id[i], 16);
    require(result.ec == std::errc{} && result.ptr == p + 2, "invalid device UUID");
  }
  static thread_local Timeline timeline;
  timeline.check(input.device_id, input.fence, value);
  timeline_value = value;
#  endif
  require(ba_device_matches(device, input), "lease device UUID or fence mismatch");
  impl->queue = device->gpu_queue_create();
  require(impl->queue && (impl->interop = impl->queue->graphics_interop_create()),
          "lease interop unavailable");
  GraphicsInteropBuffer buffer;
#  ifdef __APPLE__
  buffer.assign(GraphicsInteropDevice::METAL, input.handle, input.bytes);
#  else
  const int fd = fcntl(memory, F_DUPFD_CLOEXEC, 3);
  require(fd >= 0, "invalid memory FD");
  buffer.assign(GraphicsInteropDevice::VULKAN, fd, input.bytes);
#  endif
  impl->interop->set_buffer(buffer);
  ba_frame.src = impl->interop->map();
  require(ba_frame.src, "lease memory import failed");
#  ifdef __linux__
  impl->audit.emplace(ba_frame.src, input.bytes);
#  endif
  ba_frame.input = input;
  ba_frame.geom = mesh;
  // A warm BSG cache hit leaves all mesh sockets clean. tag_update alone
  // sets the rebuild flag but Cycles schedules compute_bvh only for dirty
  // geometry (or a changed primitive offset).
  mesh->tag_modified();
  mesh->tag_update(session.scene.get(), true);
#else
  throw std::runtime_error("external leases unsupported on this platform");
#endif
}

void ExternalLease::verify_upload()
{
  require(ba_frame.built && ba_frame.complete, "incomplete external mesh upload");
}

std::string ExternalLease::stats() const
{
#if defined(__linux__) || defined(__APPLE__)
  verify_upload();
  return nlohmann::json{{"host_readback_bytes", impl->readback()},
                        {"vertices", ba_frame.input.count},
                        {"triangles", ba_frame.input.triangles}}
      .dump();
#else
  return "{}";
#endif
}
} // namespace ba
