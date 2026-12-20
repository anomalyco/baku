# Full images normally all wait in deferred_updates until the last decoder
# finishes. On a discrete GPU that holds every decoded pixel twice during
# upload. Bound concurrent large decodes and use the pinned device_image
# uploader as soon as each is ready. Its ba_staging() already handles device
# errors, host fallback, padding and the shared-pointer exclusion.
set(source "${cycles}/scene/image_cache.cpp")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${source}")
file(READ "${source}" image_cache)
replace_once(image_cache "#include <algorithm>"
  [=[#include <algorithm>
#include "image_upload.h"]=])
replace_once(image_cache "  /* Get metadata. */"
  [=[  const ba::ImageUpload upload(device.info.type == DEVICE_OPTIX, ba_frame.atlas,
                               metadata.width, metadata.height);

  /* Get metadata. */]=])
replace_once(image_cache "  return mem;\n}\n\ndevice_image *ImageCache::load_image_full"
  [=[  if (upload.stream()) {
    thread_scoped_lock lock(device_mutex);
    mem->copy_to_device();
    deferred_updates.erase(mem);
  }
  return mem;
}

device_image *ImageCache::load_image_full]=])
set(generated "${CMAKE_CURRENT_BINARY_DIR}/worker_image_cache.cpp")
file(CONFIGURE OUTPUT "${generated}" CONTENT "@image_cache@" @ONLY)
target_sources(ba-cycles-worker PRIVATE "${generated}")
