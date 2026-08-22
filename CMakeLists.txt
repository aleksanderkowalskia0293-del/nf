cmake_minimum_required(VERSION 3.20)

if(MSVC)
    string(REPLACE "/Ob2" "/Ob3" CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE}")
    string(REPLACE "/Ob2" "/Ob3" CMAKE_C_FLAGS_RELEASE "${CMAKE_C_FLAGS_RELEASE}")
endif()

project(NanoForge VERSION 1.0.0 LANGUAGES CXX)

# =============================================================================
# C++ standard
# =============================================================================
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# =============================================================================
# Options
# =============================================================================
option(NF_BUILD_TESTS    "Build unit tests"           OFF)
option(NF_BUILD_TOOLS    "Build CLI tools"            ON)
option(NF_USE_OPENCL     "Enable OpenCL backend"      OFF)
option(NF_USE_SYCL       "Enable Intel SYCL backend"  OFF)
option(NF_USE_ONEMKL     "Use Intel oneMKL for GEMM"  OFF)
option(NF_ENABLE_LTO     "Enable link-time optimisation" OFF)
option(NF_USE_AVX2       "Enable hand-written AVX2/FMA GEMM kernels (ignored if NF_USE_ONEMKL=ON)" OFF)

# Explicit SIMD target — overrides NF_USE_AVX2 when set to AVX1.
# Use AVX1 for laptops/older machines: 3rd-gen Intel Core (Ivy Bridge, 2012)
# and 2nd-gen (Sandy Bridge, 2011) have 256-bit AVX float ops but no FMA3,
# which only arrived with 4th-gen Haswell (2013). Building with AVX2/FMA
# flags on these CPUs causes "illegal instruction" crashes even with our
# runtime detection, because /arch:AVX2 affects the WHOLE compilation unit,
# not just the explicit SIMD intrinics calls.
#
#   AUTO  - AVX2 if NF_USE_AVX2=ON, else AVX1            (default, desktops)
#   AVX2  - force AVX2+FMA compilation (Haswell 2013+)
#   AVX1  - force AVX1-only compilation, NO FMA           (Sandy/Ivy Bridge, ARM laptops with old emulation, etc.)
#   NONE  - no explicit /arch flag, safest, slowest
set(NF_TARGET_ARCH "AUTO" CACHE STRING
    "SIMD target: AUTO, AVX2, AVX1, or NONE")
set_property(CACHE NF_TARGET_ARCH PROPERTY STRINGS AUTO AVX2 AVX1 NONE)

# =============================================================================
# Platform detection
# =============================================================================
if(WIN32)
    add_compile_definitions(_CRT_SECURE_NO_WARNINGS NOMINMAX WIN32_LEAN_AND_MEAN)
endif()

# =============================================================================
# Compiler flags
# =============================================================================

if(MSVC)
    # /arch:AVX2 is REQUIRED for the hand-written SIMD GEMM kernels in
    # simd_gemm.hpp (_mm256_fmadd_ps and friends need AVX2+FMA3).
    # /arch:AVX alone does NOT enable FMA on MSVC and silently falls back
    # to slower multiply+add sequences, or may not compile FMA intrinsics
    # at all depending on the MSVC version.
    #
    # IMPORTANT: /arch:AVX2 applies to the WHOLE translation unit, not just
    # the explicit intrinsic calls. The runtime cpu_features() check in
    # simd_gemm.hpp only guards our hand-written kernels; it cannot prevent
    # the compiler from auto-vectorising OTHER loops with AVX2 instructions.
    # This binary will crash with "illegal instruction" on a CPU without
    # AVX2 support (anything older than ~2013 Intel Haswell / AMD Excavator).
    # If you need to support pre-AVX2 CPUs, build a second binary with
    # /arch:AVX (or no /arch flag) and ship both, selecting at install time.
    add_compile_options(/W3 /openmp) #  /fp:fast
    add_compile_definitions(_USE_MATH_DEFINES)
    if(NOT NF_USE_ONEMKL)
        if(NF_TARGET_ARCH STREQUAL "AVX2")
            add_compile_options(/arch:AVX2)
            message(STATUS "  SIMD target    : AVX2+FMA (explicit)")
        elseif(NF_TARGET_ARCH STREQUAL "AVX1")
            add_compile_options(/arch:AVX)
            message(STATUS "  SIMD target    : AVX1 only, no FMA (explicit — Sandy/Ivy Bridge)")
        elseif(NF_TARGET_ARCH STREQUAL "NONE")
            message(STATUS "  SIMD target    : none (no /arch flag — safest, slowest)")
        elseif(NF_USE_AVX2)
            add_compile_options(/arch:AVX2)
            message(STATUS "  SIMD target    : AVX2+FMA (auto, NF_USE_AVX2=ON)")
        else()
            add_compile_options(/arch:AVX)
            message(STATUS "  SIMD target    : AVX1 only, no FMA (auto, NF_USE_AVX2=OFF)")
        endif()
    endif()

    # /O2 tylko w Release (żeby nie gryźć się z /RTC1)
    add_compile_options($<$<CONFIG:Release>:/O2>)
    add_compile_options($<$<CONFIG:Release>:/Ob3>)      # aggressive inlining
    add_compile_options($<$<CONFIG:Release>:/GL>)       # whole-program optimisation
    add_link_options($<$<CONFIG:Release>:/LTCG>)        # link-time code generation
    add_compile_options($<$<CONFIG:Release>:/DNDEBUG>)  # disable asserts
    # add_compile_options($<$<CONFIG:Release>:/Gy /Gw /Oi /Ot /Zc:inline>) 
    # add_link_options($<$<CONFIG:Release>:/OPT:REF /OPT:ICF>) 
    # add_compile_definitions($<$<CONFIG:Release>:NDEBUG>)

else()
    # GCC/Clang
    add_compile_options(
        -Wall -Wextra -O3
        -ffast-math
        -funroll-loops
        -ffunction-sections
        -fdata-sections
    )
    if(NOT NF_USE_ONEMKL)
        if(NF_TARGET_ARCH STREQUAL "AVX2")
            add_compile_options(-mavx2 -mfma)
            message(STATUS "  SIMD target    : AVX2+FMA (explicit)")
        elseif(NF_TARGET_ARCH STREQUAL "AVX1")
            add_compile_options(-mavx -mno-fma)
            message(STATUS "  SIMD target    : AVX1 only, no FMA (explicit — Sandy/Ivy Bridge)")
        elseif(NF_TARGET_ARCH STREQUAL "NONE")
            message(STATUS "  SIMD target    : none (portable, slowest)")
        elseif(NF_USE_AVX2)
            add_compile_options(-mavx2 -mfma)
            message(STATUS "  SIMD target    : AVX2+FMA (auto, NF_USE_AVX2=ON)")
        else()
            add_compile_options(-mavx -mno-fma)
            message(STATUS "  SIMD target    : AVX1 only, no FMA (auto, NF_USE_AVX2=OFF)")
        endif()
    endif()
    # NOTE: -march=native was removed as the default because it can enable
    # AVX-512 or other instructions not present on the deployment machine
    # if you build on one CPU and run on another. Use NF_TARGET_ARCH=AVX2
    # or AVX1 for portable binaries, or set -march=native manually via
    # CMAKE_CXX_FLAGS if you know build and run machines always match.

    if(APPLE)
        add_link_options($<$<CONFIG:Release>:-flto>)
        add_link_options($<$<CONFIG:Release>:-Wl,-dead_strip>)
    else()
        add_link_options($<$<CONFIG:Release>:-flto>)
        add_link_options($<$<CONFIG:Release>:-Wl,--gc-sections>)
    endif()

    find_package(OpenMP QUIET)
    if(OpenMP_CXX_FOUND)
        link_libraries(OpenMP::OpenMP_CXX)
    endif()
endif()


if(NF_ENABLE_LTO AND NOT CMAKE_BUILD_TYPE STREQUAL "Debug")
    cmake_policy(SET CMP0069 NEW)
    foreach(tgt nanoforge nanoforge_static nf_cli)
        set_property(TARGET ${tgt} PROPERTY INTERPROCEDURAL_OPTIMIZATION TRUE)
    endforeach()
endif()

# =============================================================================
# Optional backends
# =============================================================================
if(NF_USE_OPENCL)
    find_package(OpenCL REQUIRED)
    add_compile_definitions(NF_USE_OPENCL)
endif()

if(NF_USE_SYCL)
    find_package(IntelSYCL REQUIRED)
    add_compile_definitions(NF_USE_SYCL)
endif()

if(NF_USE_ONEMKL)
    find_package(MKL REQUIRED)
    add_compile_definitions(NF_USE_ONEMKL)
endif()

# =============================================================================
# Include paths
# =============================================================================
set(NF_INCLUDE_DIRS
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/include/model
    ${CMAKE_CURRENT_SOURCE_DIR}/include/backend
    ${CMAKE_CURRENT_SOURCE_DIR}/include/api
)

# =============================================================================
# NanoForge shared library (DLL on Windows)
# =============================================================================
add_library(nanoforge SHARED
    src/api/nanoforge_api.cpp
)

target_include_directories(nanoforge PRIVATE ${NF_INCLUDE_DIRS})
target_compile_definitions(nanoforge PRIVATE NF_BUILD_DLL)

if(NF_USE_OPENCL)
    target_link_libraries(nanoforge PRIVATE OpenCL::OpenCL)
endif()
if(NF_USE_SYCL)
    target_link_libraries(nanoforge PRIVATE IntelSYCL::SYCL)
endif()
if(NF_USE_ONEMKL)
    target_link_libraries(nanoforge PRIVATE MKL::MKL)
endif()

# Threads (for std::thread in ops.hpp)
find_package(Threads REQUIRED)
target_link_libraries(nanoforge PRIVATE Threads::Threads)

# Windows-specific: generate import library alongside DLL
if(WIN32)
    set_target_properties(nanoforge PROPERTIES
        WINDOWS_EXPORT_ALL_SYMBOLS OFF  # we use explicit __declspec
        PREFIX ""
        SUFFIX ".dll"
    )
endif()

# =============================================================================
# NanoForge static library (for linking into tools / tests without DLL)
# =============================================================================
add_library(nanoforge_static STATIC
    src/api/nanoforge_api.cpp
)
target_include_directories(nanoforge_static PRIVATE ${NF_INCLUDE_DIRS})
target_compile_definitions(nanoforge_static PRIVATE NF_BUILD_DLL)
target_link_libraries(nanoforge_static PRIVATE Threads::Threads)

# =============================================================================
# CLI Tool: nf_cli
# =============================================================================
if(NF_BUILD_TOOLS)
    add_executable(nf_cli tools/nf_cli.cpp)
    target_include_directories(nf_cli PRIVATE ${NF_INCLUDE_DIRS})
    target_compile_definitions(nf_cli PRIVATE NF_BUILD_DLL)
    target_link_libraries(nf_cli PRIVATE nanoforge_static Threads::Threads)
    if(WIN32)
        target_compile_definitions(nf_cli PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
    endif()
endif()

# =============================================================================
# Tests
# =============================================================================
if(NF_BUILD_TESTS)
    enable_testing()

    add_executable(test_tensor   tests/test_tensor.cpp)
    add_executable(test_ops      tests/test_ops.cpp)
    add_executable(test_model    tests/test_model.cpp)
    add_executable(test_api      tests/test_api.cpp)
    add_executable(test_tokenizer tests/test_tokenizer.cpp)
    add_executable(test_tokenizer_fixes tests/test_tokenizer_fixes.cpp)

    foreach(tgt
        test_tensor test_ops test_model test_api test_tokenizer test_tokenizer_fixes)
        target_include_directories(${tgt} PRIVATE ${NF_INCLUDE_DIRS})
        target_link_libraries(${tgt} PRIVATE nanoforge_static Threads::Threads)
        add_test(NAME ${tgt} COMMAND ${tgt})
    endforeach()
endif()

# =============================================================================
# Install rules
# =============================================================================
install(TARGETS nanoforge nanoforge_static
    RUNTIME DESTINATION bin
    LIBRARY DESTINATION lib
    ARCHIVE DESTINATION lib
)
install(FILES include/api/nanoforge.h DESTINATION include/nanoforge)
install(DIRECTORY include/model include/backend
        DESTINATION include/nanoforge)

# =============================================================================
# Summary
# =============================================================================
message(STATUS "=== NanoForge Build Configuration ===")
message(STATUS "  AVX2/FMA GEMM  : ${NF_USE_AVX2}")
message(STATUS "  OpenCL backend : ${NF_USE_OPENCL}")
message(STATUS "  SYCL backend   : ${NF_USE_SYCL}")
message(STATUS "  oneMKL GEMM    : ${NF_USE_ONEMKL}")
message(STATUS "  Build tests    : ${NF_BUILD_TESTS}")
message(STATUS "  Build tools    : ${NF_BUILD_TOOLS}")
message(STATUS "======================================")
