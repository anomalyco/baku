cmake_minimum_required(VERSION 3.24)
project(ba_cycles_worker LANGUAGES C CXX)

# Consume the Release archives produced by tools/build-blender, never its
# executable, adapter, or umbrella link interface.
foreach(input BLENDER_DIR BLENDER_BUILD_DIR BLENDER_LIBDIR BAKU_LIB_DIR)
  set(${input} "$ENV{${input}}" CACHE PATH "${input}")
  if(NOT IS_DIRECTORY "${${input}}")
    message(FATAL_ERROR "Set ${input} to a directory from the pinned Blender build")
  endif()
endforeach()
set(cycles "${BLENDER_DIR}/intern/cycles")
file(STRINGS "${BLENDER_DIR}/source/blender/blenkernel/BKE_blender_version.h" version_header
  REGEX "^#define BLENDER_VERSION(_PATCH)? ")
if(NOT version_header STREQUAL "#define BLENDER_VERSION 503;#define BLENDER_VERSION_PATCH 0")
  message(FATAL_ERROR "Requires Blender 5.3.0 (02f0899d78e3)")
endif()
set(deps "${BLENDER_LIBDIR}")
set(pkg "${CMAKE_BINARY_DIR}/package")
file(READ "${BLENDER_BUILD_DIR}/CMakeCache.txt" cache)
set(features EMBREE OPENIMAGEDENOISE CYCLES_OSL CYCLES_PATH_GUIDING OPENVDB OPENSUBDIV)
if(APPLE)
  list(APPEND features CYCLES_DEVICE_METAL)
else()
  list(APPEND features CYCLES_DEVICE_CUDA CYCLES_DEVICE_OPTIX)
endif()
foreach(feature IN LISTS features)
  if(NOT cache MATCHES "WITH_${feature}:BOOL=ON")
    message(FATAL_ERROR "Incompatible archive ABI: missing WITH_${feature}")
  endif()
endforeach()

# Build the same pinned BLAKE3 implementation as Rust, offline after cargo fetch.
set(home "$ENV{CARGO_HOME}")
if(NOT home)
  if(WIN32)
    set(home "$ENV{USERPROFILE}/.cargo")
  else()
    set(home "$ENV{HOME}/.cargo")
  endif()
endif()
file(STRINGS "${CMAKE_CURRENT_SOURCE_DIR}/../../Cargo.lock" lock REGEX "^name = |^version = ")
list(FIND lock "name = \"blake3\"" index)
math(EXPR index "${index}+1")
list(GET lock ${index} version)
string(REGEX REPLACE "version = \"(.*)\"" "\\1" version "${version}")
file(GLOB candidates "${home}/registry/src/*/blake3-${version}/c")
if(NOT candidates)
  message(FATAL_ERROR "Run cargo fetch --locked to populate blake3-${version}")
endif()
list(GET candidates 0 b3)
add_subdirectory("${b3}" blake3 EXCLUDE_FROM_ALL)

add_executable(ba-cycles-worker main.cpp control.cpp live.cpp scene.cpp
  motion.cpp curves.cpp volume.cpp bake.cpp external.cpp shader.cpp output.cpp bsg_reader.cpp)
set_target_properties(ba-cycles-worker PROPERTIES
  CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF
  BUILD_WITH_INSTALL_RPATH ON RUNTIME_OUTPUT_DIRECTORY "${pkg}")
target_include_directories(ba-cycles-worker PRIVATE
  "${BLENDER_DIR}/extern/json/include" "${cycles}" "${BLENDER_DIR}/intern/atomic" "${BLENDER_DIR}/intern/sky/include"
  "${BLENDER_DIR}/extern/cuew/include" "${BLENDER_DIR}/extern/hipew/include")
target_compile_definitions(ba-cycles-worker PRIVATE
  "CCL_NAMESPACE_BEGIN=namespace ccl {" "CCL_NAMESPACE_END=}"
  EMBREE_MAJOR_VERSION=4 PATH_GUIDING_LEVEL=5 WITH_BAKU_LIB WITH_BLENDER_GUARDEDALLOC
  WITH_EMBREE WITH_NANOVDB WITH_OCIO WITH_OPENIMAGEDENOISE WITH_OPENSUBDIV
  WITH_OPENVDB WITH_OPENVDB_BLOSC WITH_OSL WITH_PATH_GUIDING WITH_PUGIXML
  WITH_SYSTEM_PUGIXML WITH_TBB __LITTLE_ENDIAN__)
set(archives cycles_graph cycles_bvh cycles_device cycles_scene cycles_session
    cycles_subd cycles_kernel_cpu cycles_integrator cycles_kernel_osl cycles_util
    bf_intern_guardedalloc bf_intern_sky)
if(APPLE)
  target_compile_definitions(ba-cycles-worker PRIVATE WITH_METAL WITH_SSE2NEON WITH_METAL_BACKEND)
  target_include_directories(ba-cycles-worker SYSTEM PRIVATE "${deps}/sse2neon")
  set(rpath "@executable_path/lib")
  set(platform "-framework Foundation" "-framework Metal" "-framework IOKit"
      "-framework CoreGraphics" "-framework AppKit" z)
  target_link_options(ba-cycles-worker PRIVATE "-Wl,-dead_strip,-dead_strip_dylibs,-map,${CMAKE_BINARY_DIR}/worker.map")
else()
  target_compile_definitions(ba-cycles-worker PRIVATE WITH_CUDA WITH_CUDA_DYNLOAD WITH_OPTIX WITH_KERNEL_AVX2 WITH_KERNEL_SSE42)
  list(APPEND archives extern_cuew)
  if(WIN32)
    target_compile_definitions(ba-cycles-worker PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN _USE_MATH_DEFINES)
    target_compile_options(ba-cycles-worker PRIVATE /EHsc /bigobj)
    target_link_options(ba-cycles-worker PRIVATE "/MAP:${CMAKE_BINARY_DIR}/worker.map")
    set(platform ws2_32 winmm version advapi32 shell32 ole32 oleaut32 uuid psapi dbghelp shlwapi)
  else()
    if(cache MATCHES "WITH_CYCLES_DEVICE_HIP:BOOL=ON")
      list(APPEND archives extern_hipew)
      target_compile_definitions(ba-cycles-worker PRIVATE WITH_HIP WITH_HIP_DYNLOAD)
    endif()
    list(APPEND archives bf_intern_libc_compat)
    set(rpath "$ORIGIN/lib")
    set(platform dl pthread m atomic)
    target_compile_options(ba-cycles-worker PRIVATE -march=x86-64-v2)
    target_link_options(ba-cycles-worker PRIVATE "-Wl,-Map=${CMAKE_BINARY_DIR}/worker.map"
      "-Wl,-rpath-link,${BAKU_LIB_DIR}/lib")
  endif()
endif()
if(UNIX)
  target_compile_options(ba-cycles-worker PRIVATE -fexceptions -funsigned-char -fno-strict-aliasing -ffp-contract=off)
  set_target_properties(ba-cycles-worker PROPERTIES INSTALL_RPATH "${rpath}")
endif()

foreach(name IN LISTS archives)
  find_library(archive NAMES "${name}" PATHS "${BLENDER_BUILD_DIR}/lib" NO_DEFAULT_PATH NO_CACHE REQUIRED)
  list(APPEND libs "${archive}")
  unset(archive)
endforeach()
function(dep package)
  target_include_directories(ba-cycles-worker SYSTEM PRIVATE "${deps}/${package}/include")
  find_library(lib NAMES ${ARGN} PATHS "${deps}/${package}/lib" NO_DEFAULT_PATH NO_CACHE REQUIRED)
  set(libs ${libs} "${lib}" PARENT_SCOPE)
endfunction()
dep(pugixml pugixml)
dep(zstd zstd_static zstd)
dep(openpgl openpgl)
dep(openimageio OpenImageIO)
dep(openimageio OpenImageIO_Util)
dep(opencolorio OpenColorIO)
dep(openimagedenoise OpenImageDenoise)
dep(embree embree4)
dep(openvdb openvdb)
dep(opensubdiv osdCPU)
dep(osl oslexec)
dep(osl oslquery)
dep(osl oslcomp)
dep(tbb tbb12 tbb)
dep(imath Imath)
target_include_directories(ba-cycles-worker SYSTEM PRIVATE "${deps}/imath/include/Imath")
if(UNIX AND NOT APPLE)
  set(libs "-Wl,--start-group" ${libs} "-Wl,--end-group")
endif()
target_link_libraries(ba-cycles-worker PRIVATE blake3 ${libs} ${platform})

if(NOT APPLE)
  include(optix.cmake)
  include(ranges.cmake)
  if(UNIX)
    target_include_directories(ba-cycles-worker SYSTEM PRIVATE "${deps}/vulkan/include")
    target_link_libraries(ba-cycles-worker PRIVATE "${deps}/vulkan/lib/libvulkan.so")
  endif()
else()
  enable_language(OBJCXX)
  set_target_properties(ba-cycles-worker PROPERTIES OBJCXX_STANDARD 20 OBJCXX_STANDARD_REQUIRED ON)
  target_sources(ba-cycles-worker PRIVATE external_metal.mm)
endif()

add_custom_target(stage-runtime ALL
  COMMAND "${CMAKE_COMMAND}" "-DROOT=${BAKU_LIB_DIR}" "-DDEST=${pkg}"
          "-DWORKER=$<TARGET_FILE:ba-cycles-worker>" -P "${CMAKE_CURRENT_SOURCE_DIR}/stage.cmake"
  DEPENDS ba-cycles-worker VERBATIM)

# Only the production oracle needs a writable VDB fixture. The generator uses
# the same pinned OpenVDB ABI, but is not part of the worker executable.
add_executable(smoke EXCLUDE_FROM_ALL tests/smoke.cpp)
set_target_properties(smoke PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON
  RUNTIME_OUTPUT_DIRECTORY "${pkg}" BUILD_WITH_INSTALL_RPATH ON INSTALL_RPATH "${rpath}")
target_include_directories(smoke SYSTEM PRIVATE "${deps}/openvdb/include"
  "${deps}/imath/include" "${deps}/imath/include/Imath" "${deps}/tbb/include")
foreach(name openvdb imath tbb)
  find_library(fixture_dep NAMES ${name} Imath tbb12 PATHS "${deps}/${name}/lib"
               NO_DEFAULT_PATH NO_CACHE REQUIRED)
  target_link_libraries(smoke PRIVATE "${fixture_dep}")
  unset(fixture_dep)
endforeach()
if(UNIX AND NOT APPLE)
  target_link_options(smoke PRIVATE "-Wl,-rpath-link,${BAKU_LIB_DIR}/lib")
endif()
