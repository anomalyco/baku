# Compile two private, pinned Cycles translation units ahead of the archives.
# The Blender checkout, its archives and other clients remain untouched.
if(NOT cache MATCHES "OPTIX_INCLUDE_DIR:(PATH|FILEPATH)=([^\r\n]+)")
  message(FATAL_ERROR "Missing OPTIX_INCLUDE_DIR in the Blender build")
endif()
target_include_directories(ba-cycles-worker SYSTEM PRIVATE "${CMAKE_MATCH_2}")
target_include_directories(ba-cycles-worker PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")

function(replace_once var before after)
  string(FIND "${${var}}" "${before}" first)
  string(FIND "${${var}}" "${before}" last REVERSE)
  if(first EQUAL -1 OR NOT first EQUAL last)
    message(FATAL_ERROR "Pinned Cycles source mismatch: ${before}")
  endif()
  string(REPLACE "${before}" "${after}" replaced "${${var}}")
  set(${var} "${replaced}" PARENT_SCOPE)
endfunction()

set(source "${cycles}/device/optix/device_impl.cpp")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${source}")
file(READ "${source}" optix)
replace_once(optix "#include \"device/ba_external.h\""
  "#include \"device/ba_external.h\"\n#include \"tlas.h\"")
replace_once(optix "optix_assert(optixAccelComputeMemoryUsage(context, &options, &build_input, 1, &sizes));"
  [=[optix_assert(optixAccelComputeMemoryUsage(context, &options, &build_input, 1, &sizes));
  if (operation == OPTIX_BUILD_OPERATION_UPDATE)
    sizes.tempSizeInBytes = sizes.tempUpdateSizeInBytes;
  if (!bvh->params.top_level)
    ++ba::blas_builds;
  else if (operation == OPTIX_BUILD_OPERATION_UPDATE)
    ++ba::tlas_refits;
  else
    ++ba::tlas_builds;]=])
# Defer freeing the old TLAS until we know the complete new instance list.
replace_once(optix [=[    bvh_optix->as_data->free();
    bvh_optix->traversable_handle = 0;
    bvh_optix->motion_transform_data->free();]=]
  "    bvh_optix->motion_transform_data->free();")
replace_once(optix "    instances.resize(num_instances);"
  [=[    instances.resize(num_instances);
    static thread_local ba::Tlas previous;
    const bool update = previous.sync(bvh_optix, instances, refit && !use_fast_trace_bvh &&
                                      !pipeline_options.usesMotionBlur);
    if (!update) {
      bvh_optix->as_data->free();
      bvh_optix->traversable_handle = 0;
    }]=])
replace_once(optix "build_optix_bvh(bvh_optix, OPTIX_BUILD_OPERATION_BUILD, build_input, 0)"
  "build_optix_bvh(bvh_optix, update ? OPTIX_BUILD_OPERATION_UPDATE : OPTIX_BUILD_OPERATION_BUILD, build_input, 0)")
replace_once(optix "    tlas_handle = bvh_optix->traversable_handle;"
  "    previous.handle = tlas_handle = bvh_optix->traversable_handle;")
set(generated "${CMAKE_CURRENT_BINARY_DIR}/worker_optix.cpp")
file(CONFIGURE OUTPUT "${generated}" CONTENT "#define CYCLES_RUNTIME_OPTIX_ROOT_DIR \"\"\n@optix@" @ONLY)
target_sources(ba-cycles-worker PRIVATE "${generated}")
