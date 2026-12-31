#pragma once
#ifdef __linux__
#  include "bsg_reader.h"
#  include <vulkan/vulkan.h>
#  include <cstdint>
#  include <fcntl.h>
#  include <unistd.h>
#  include <cstring>

namespace ba
{
// CUDA stream waits have no timeout, and a hung stream cannot be safely
// destroyed. Check the exported timeline on the same physical device before
// enqueuing the CUDA acquire. Reuse the logical device across live requests.
class Timeline
{
  VkInstance instance = VK_NULL_HANDLE;
  VkDevice device = VK_NULL_HANDLE;
  PFN_vkImportSemaphoreFdKHR import_fd = nullptr;
  std::array<uint8_t, VK_UUID_SIZE> uuid{};

  void open(const uint8_t *id)
  {
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.apiVersion = VK_API_VERSION_1_2;
    VkInstanceCreateInfo info{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    info.pApplicationInfo = &app;
    require(vkCreateInstance(&info, nullptr, &instance) == VK_SUCCESS,
            "cannot create Vulkan instance");
    uint32_t count = 0;
    require(vkEnumeratePhysicalDevices(instance, &count, nullptr) == VK_SUCCESS && count,
            "no Vulkan devices");
    std::vector<VkPhysicalDevice> devices(count);
    require(vkEnumeratePhysicalDevices(instance, &count, devices.data()) == VK_SUCCESS,
            "cannot enumerate Vulkan devices");
    for (auto physical : devices) {
      VkPhysicalDeviceIDProperties identity{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
      VkPhysicalDeviceProperties2 props{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &identity};
      vkGetPhysicalDeviceProperties2(physical, &props);
      if (std::memcmp(id, identity.deviceUUID, VK_UUID_SIZE))
        continue;
      std::memcpy(uuid.data(), id, uuid.size());
      const float priority = 1;
      VkDeviceQueueCreateInfo queue{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
      queue.queueCount = 1;
      queue.pQueuePriorities = &priority;
      VkPhysicalDeviceTimelineSemaphoreFeatures timeline{
          VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES};
      timeline.timelineSemaphore = VK_TRUE;
      const char *extensions[] = {VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME};
      VkDeviceCreateInfo create{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &timeline};
      create.queueCreateInfoCount = 1;
      create.pQueueCreateInfos = &queue;
      create.enabledExtensionCount = 1;
      create.ppEnabledExtensionNames = extensions;
      require(vkCreateDevice(physical, &create, nullptr, &device) == VK_SUCCESS,
              "cannot create Vulkan timeline device");
      import_fd = reinterpret_cast<PFN_vkImportSemaphoreFdKHR>(
          vkGetDeviceProcAddr(device, "vkImportSemaphoreFdKHR"));
      require(import_fd, "Vulkan timeline import unavailable");
      return;
    }
    throw std::runtime_error("lease UUID has no matching Vulkan device");
  }

public:
  ~Timeline()
  {
    if (device)
      vkDestroyDevice(device, nullptr);
    if (instance)
      vkDestroyInstance(instance, nullptr);
  }
  void check(const uint8_t *id, int fd, uint64_t value)
  {
    if (!instance)
      open(id);
    require(device && import_fd && !std::memcmp(uuid.data(), id, uuid.size()),
            "wrong timeline device UUID");
    VkSemaphoreTypeCreateInfo type{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
    type.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
    VkSemaphoreCreateInfo info{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, &type};
    VkSemaphore semaphore = VK_NULL_HANDLE;
    require(vkCreateSemaphore(device, &info, nullptr, &semaphore) == VK_SUCCESS,
            "cannot create timeline semaphore");
    VkImportSemaphoreFdInfoKHR desc{VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_FD_INFO_KHR};
    desc.semaphore = semaphore;
    desc.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT;
    desc.fd = fcntl(fd, F_DUPFD_CLOEXEC, 3);
    bool ready = false;
    if (desc.fd >= 0) {
      if (import_fd(device, &desc) == VK_SUCCESS) {
        VkSemaphoreWaitInfo wait{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
        wait.semaphoreCount = 1;
        wait.pSemaphores = &semaphore;
        wait.pValues = &value;
        ready = vkWaitSemaphores(device, &wait, UINT64_MAX) == VK_SUCCESS;
      } else {
        close(desc.fd);
      }
    }
    vkDestroySemaphore(device, semaphore, nullptr);
    require(ready, "invalid or unsignaled timeline fence");
  }
};
} // namespace ba
#endif
