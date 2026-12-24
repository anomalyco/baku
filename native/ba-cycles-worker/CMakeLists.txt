cmake_minimum_required(VERSION 3.24)
# CMAKE_PROJECT_Blender_INCLUDE for the pinned standalone SDK. 5.3's root
# project incorrectly disables Cycles (and hence OSL/OpenPGL discovery) with
# Python off, even for the standalone targets. Undo just that dependency;
# leave all other feature checks and the upstream checkout intact.
if(CMAKE_PROJECT_NAME STREQUAL "Blender")
  if(NOT TARGET cycles_util)
    macro(keep_standalone_cycles name access value)
      if("${access}" STREQUAL "MODIFIED_ACCESS" AND "${_dependency}" STREQUAL "WITH_PYTHON")
        set(WITH_CYCLES ON PARENT_SCOPE)
      endif()
    endmacro()
    variable_watch(WITH_CYCLES keep_standalone_cycles)
    add_compile_definitions(WITH_BAKU_CYCLES)
    set(POSTCONFIGURE_SCRIPT "${CMAKE_CURRENT_LIST_FILE}")
  else()
    # The standalone branch declares guardedalloc but omits its header-only
    # profile dependency. Resolve the graph without building guardedalloc.
    add_subdirectory(intern/profile)
    if(MSVC)
      # MikkTSpace uses the non-standard global uint alias. MSVC has no
      # sys/types.h typedef and the standalone allocator no longer supplies it.
      file(CONFIGURE OUTPUT "${CMAKE_BINARY_DIR}/mikk_uint.h" CONTENT "using uint = unsigned int;\n")
      set_property(SOURCE "${CMAKE_SOURCE_DIR}/intern/cycles/scene/mesh.cpp"
        TARGET_DIRECTORY cycles_scene APPEND PROPERTY COMPILE_OPTIONS
        "/FI${CMAKE_BINARY_DIR}/mikk_uint.h")
    endif()
    set(sdk cycles_graph cycles_bvh cycles_device cycles_scene cycles_session
        cycles_subd cycles_kernel_cpu cycles_integrator cycles_kernel_osl cycles_util bf_intern_sky)
    if(NOT APPLE)
      list(APPEND sdk extern_cuew)
      if(UNIX)
        list(APPEND sdk extern_hipew bf_intern_libc_compat)
      endif()
    endif()
    add_custom_target(ba-cycles-sdk)
    add_dependencies(ba-cycles-sdk ${sdk})
  endif()
  return()
endif()

project(ba_cycles_worker LANGUAGES C CXX)

option(BA_CYCLES_SLIM
  "Stage a slim worker package; omit OSL/OpenVDB when the pinned archives allow it" OFF)

# Consume only the standalone Release SDK archives.
foreach(input BLENDER_DIR BLENDER_BUILD_DIR BLENDER_LIBDIR)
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
if(NOT cache MATCHES "WITH_BLENDER:BOOL=OFF" OR NOT cache MATCHES "WITH_CYCLES_STANDALONE:BOOL=ON")
  message(FATAL_ERROR "Run tools/build-cycles-sdk for standalone archives")
endif()
set(features EMBREE OPENIMAGEDENOISE CYCLES_PATH_GUIDING OPENSUBDIV)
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

# OSL and OpenVDB are hard-wired into the pinned Cycles archives when the
# Blender cache enabled them: libcycles_scene contains OSLManager/OSLNode/
# OSLCompiler and OpenVDB image/volume references in objects the worker pulls,
# libcycles_kernel_cpu references the OSL kernel, and volume.cpp calls OpenVDB
# directly. Never drop a library that the archive ABI still requires. Slim
# mode mirrors the archive features and can omit them only when the archives
# themselves were built without them.
if(cache MATCHES "WITH_CYCLES_OSL:BOOL=ON")
  set(with_osl ON)
elseif(cache MATCHES "WITH_CYCLES_OSL:BOOL=OFF" AND BA_CYCLES_SLIM)
  set(with_osl OFF)
else()
  message(FATAL_ERROR "Incompatible archive ABI: missing WITH_CYCLES_OSL")
endif()
if(cache MATCHES "WITH_OPENVDB:BOOL=ON")
  if(NOT cache MATCHES "WITH_OPENVDB_BLOSC:BOOL=ON")
    message(FATAL_ERROR "Incompatible archive ABI: missing WITH_OPENVDB_BLOSC")
  endif()
  set(with_openvdb ON)
elseif(cache MATCHES "WITH_OPENVDB:BOOL=OFF" AND BA_CYCLES_SLIM)
  set(with_openvdb OFF)
else()
  message(FATAL_ERROR "Incompatible archive ABI: missing WITH_OPENVDB")
endif()
if(BA_CYCLES_SLIM)
  if(with_osl)
    message(STATUS "BA_CYCLES_SLIM: retaining OSL (archives built with WITH_CYCLES_OSL=ON)")
  endif()
  if(with_openvdb)
    message(STATUS "BA_CYCLES_SLIM: retaining OpenVDB (archives built with WITH_OPENVDB=ON)")
  endif()
endif()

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
  motion.cpp curves.cpp volume.cpp bake.cpp external.cpp shader.cpp output.cpp aovs.cpp
  bsg_reader.cpp)
set_target_properties(ba-cycles-worker PROPERTIES
  CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF
  BUILD_WITH_INSTALL_RPATH ON RUNTIME_OUTPUT_DIRECTORY "${pkg}")
target_include_directories(ba-cycles-worker PRIVATE
  "${BLENDER_DIR}/extern/json/include" "${cycles}" "${BLENDER_DIR}/intern/atomic" "${BLENDER_DIR}/intern/sky/include"
  "${BLENDER_DIR}/intern/mikktspace"
  "${BLENDER_DIR}/extern/cuew/include" "${BLENDER_DIR}/extern/hipew/include")
target_compile_definitions(ba-cycles-worker PRIVATE
  "CCL_NAMESPACE_BEGIN=namespace ccl {" "CCL_NAMESPACE_END=}"
  EMBREE_MAJOR_VERSION=4 PATH_GUIDING_LEVEL=5 WITH_BAKU_CYCLES
  WITH_EMBREE WITH_OCIO WITH_OPENIMAGEDENOISE WITH_OPENSUBDIV
  WITH_PATH_GUIDING WITH_PUGIXML WITH_SYSTEM_PUGIXML WITH_TBB __LITTLE_ENDIAN__)
if(NOT BA_CYCLES_SLIM OR cache MATCHES "WITH_NANOVDB:BOOL=ON")
  target_compile_definitions(ba-cycles-worker PRIVATE WITH_NANOVDB)
endif()
if(with_openvdb)
  target_compile_definitions(ba-cycles-worker PRIVATE WITH_OPENVDB WITH_OPENVDB_BLOSC)
endif()
if(with_osl)
  target_compile_definitions(ba-cycles-worker PRIVATE WITH_OSL)
endif()
set(archives cycles_graph cycles_bvh cycles_device cycles_scene cycles_session
    cycles_subd cycles_kernel_cpu cycles_integrator)
if(with_osl)
  list(APPEND archives cycles_kernel_osl)
endif()
list(APPEND archives cycles_util bf_intern_sky)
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
    target_compile_options(ba-cycles-worker PRIVATE /EHsc /bigobj /utf-8)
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
    file(GLOB vendor_dirs "${deps}/*/lib")
    list(JOIN vendor_dirs ":" rpath_link)
    target_link_options(ba-cycles-worker PRIVATE "-Wl,-Map=${CMAKE_BINARY_DIR}/worker.map"
      "-Wl,-rpath-link,${rpath_link}")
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
if(with_openvdb)
  dep(openvdb openvdb)
endif()
dep(opensubdiv osdCPU)
if(with_osl)
  dep(osl oslexec)
  dep(osl oslquery)
  dep(osl oslcomp)
endif()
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
  include(image_upload.cmake)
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
  COMMAND "${CMAKE_COMMAND}" "-DROOT=${BLENDER_DIR}" "-DDEPS=${deps}"
          "-DKERNEL_DIR=${PORTABLE_BLENDER_DIR}/5.3/scripts/addons_core/cycles/lib"
          "-DSHADER_DIR=${PORTABLE_BLENDER_DIR}/5.3/scripts/addons_core/cycles/shader" "-DDEST=${pkg}"
          "-DWORKER=$<TARGET_FILE:ba-cycles-worker>" "-DSLIM=${BA_CYCLES_SLIM}"
          -P "${CMAKE_CURRENT_SOURCE_DIR}/stage.cmake"
  DEPENDS ba-cycles-worker VERBATIM)

# Only the production oracle needs a writable VDB fixture. The generator uses
# the same pinned OpenVDB ABI, but is not part of the worker executable.
if(with_openvdb)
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
    target_link_options(smoke PRIVATE "-Wl,-rpath-link,${rpath_link}")
  endif()
endif()
