# The pinned builder knows exactly which mesh ranges changed but discards
# offsets before copying its packed arrays. Preserve them in a private TU.
set(source "${cycles}/scene/geometry_attributes.cpp")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${source}")
file(READ "${source}" attributes)
replace_once(attributes "  void reserve(const size_t attr_size)"
  "  ba::Ranges dirty;\n  void reserve(const size_t attr_size)")
replace_once(attributes "data.tag_modified();" "dirty.add(offset, attr_size); data.tag_modified();")
foreach(table tri_verts attr_normal attr_float2 attr_float3)
  if(table STREQUAL "tri_verts")
    set(vertices true)
  else()
    set(vertices false)
  endif()
  replace_once(attributes "${table}.data.copy_to_device_if_modified();"
    "${table}.dirty.upload(${table}.data, ${vertices});")
endforeach()
set(generated "${CMAKE_CURRENT_BINARY_DIR}/worker_attributes.cpp")
file(CONFIGURE OUTPUT "${generated}" CONTENT "#define BA_ATTRIBUTE_BUILDER\n#include \"ranges.h\"\n@attributes@" @ONLY)
target_sources(ba-cycles-worker PRIVATE "${generated}")
