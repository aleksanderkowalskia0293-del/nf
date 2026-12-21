cmake_minimum_required(VERSION 3.20)

project(NanoForge VERSION 1.2.2 LANGUAGES CXX)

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

# Coding-agent sandbox backends (nf_cli agent). Default ON on their native
# platform, OFF cross-platform, since each depends on host-specific
# tooling (Podman CLI on the PATH; Hyper-V + Windows SDK's computecore.h
# on Windows). "auto" backend selection at runtime (see AgentConfig::
# resolve_backend in include/agent/agent_config.hpp) is a NO-OP unless the
# matching option here was ON at configure time — resolve_backend()
# throws a clear error rather than silently falling back if the request
# doesn't match what this build was compiled with.
option(NF_AGENT_USE_PODMAN "Enable the Podman sandbox backend for the coding agent (Linux/macOS)" OFF)
option(NF_AGENT_USE_HYPERV "Enable the Hyper-V sandbox backend for the coding agent (Windows only, requires Windows SDK's computecore.h)" OFF)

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

# Fail fast with a clear message rather than a wall of missing-header
# errors deep in sandbox_hyperv.cpp if someone forces this ON cross-platform.
if(NF_AGENT_USE_HYPERV AND NOT WIN32)
    message(FATAL_ERROR
        "NF_AGENT_USE_HYPERV=ON requires Windows (Host Compute Service API, "
        "computecore.h, is Windows-only). Use NF_AGENT_USE_PODMAN on Linux/macOS instead.")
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
    add_compile_options(/W3) # /fp:fast   (no /openmp: nothing in the code uses OpenMP; threading is the built-in pool)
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

    add_compile_options($<$<CONFIG:Release>:/O2>)
    
    string(REPLACE "/Ob2" "/Ob3" CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE}")
    string(REPLACE "/Ob2" "/Ob3" CMAKE_C_FLAGS_RELEASE "${CMAKE_C_FLAGS_RELEASE}")

    add_compile_options($<$<CONFIG:Release>:/Ob3>)      # aggressive inlining
    if(NOT CMAKE_CXX_COMPILER_ID MATCHES "IntelLLVM|Clang")
        add_compile_options($<$<CONFIG:Release>:/GL>)
    endif()
    add_link_options($<$<CONFIG:Release>:/LTCG>)        # link-time code generation
    add_compile_options($<$<CONFIG:Release>:/DNDEBUG>)  # disable asserts
    # add_compile_options($<$<CONFIG:Release>:/Gy /Gw /Oi /Ot /Zc:inline>) 
    # add_link_options($<$<CONFIG:Release>:/OPT:REF /OPT:ICF>) 
    # add_compile_definitions($<$<CONFIG:Release>:NDEBUG>)
    if(CMAKE_CXX_COMPILER_ID MATCHES "IntelLLVM")
        add_compile_options(
            $<$<CONFIG:Debug>:/sdl>
        )
    else()
        add_compile_options(
            $<$<CONFIG:Debug>:/sdl>
            $<$<CONFIG:Debug>:/analyze:quiet>
            $<$<CONFIG:Debug>:/fsanitize=address>
        )
        add_link_options($<$<CONFIG:Debug>:/fsanitize=address>)
    endif()
else()
    # GCC/Clang
    add_compile_options(
        -Wall
        -Wextra
        $<$<CONFIG:Release>:-O3>
        $<$<CONFIG:Release>:-funroll-loops>
        $<$<CONFIG:Release>:-ffunction-sections>
        $<$<CONFIG:Release>:-fdata-sections>
        
        $<$<CONFIG:Debug>:-Wshadow>
        $<$<CONFIG:Debug>:-Wconversion>
        $<$<CONFIG:Debug>:-Wsign-conversion>
        $<$<CONFIG:Debug>:-Wformat=2>
        $<$<CONFIG:Debug>:-Wnull-dereference>
        $<$<CONFIG:Debug>:-fno-omit-frame-pointer>
        $<$<CONFIG:Debug>:-fsanitize=address>
    )
    add_link_options($<$<CONFIG:Debug>:-fsanitize=address>)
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

    # (A link-only -flto did nothing without -flto at compile time; LTO is now
    # enabled properly per target via NF_ENABLE_LTO at the end of this file.)
    if(APPLE)
        add_link_options($<$<CONFIG:Release>:-Wl,-dead_strip>)
    else()
        add_link_options($<$<CONFIG:Release>:-Wl,--gc-sections>)
    endif()
    # OpenMP intentionally NOT linked: no #pragma omp anywhere, it only added a
    # second (spin-waiting) thread runtime next to the built-in pool.
endif()

set(CMAKE_POLICY_DEFAULT_CMP0091 NEW)

if(MSVC AND CMAKE_CXX_COMPILER_ID MATCHES "IntelLLVM|Clang")
    set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreadedDLL" CACHE STRING "" FORCE)
endif()

# =============================================================================
# Optional backends
# =============================================================================
if(NF_USE_OPENCL)
    find_package(OpenCL REQUIRED)
    add_compile_definitions(NF_USE_OPENCL)
endif()

if(NF_USE_SYCL)
    # NVIDIA / AMD GPUs: build with an intel/llvm-based compiler (icpx or clang++ -fsycl) plus the vendor plugins, and add the targets here, e.g.
    #   -DNF_SYCL_FORCE=ON -DNF_SYCL_EXTRA_FLAGS="-fsycl-targets=spir64,nvptx64-nvidia-cuda -Xsycl-target-backend=nvptx64-nvidia-cuda --cuda-gpu-arch=sm_86"
    #   -DNF_SYCL_EXTRA_FLAGS="-fsycl-targets=spir64,amdgcn-amd-amdhsa -Xsycl-target-backend=amdgcn-amd-amdhsa --offload-arch=gfx1030"
    # Keep spir64 in the list: an AOT-only target list leaves other devices without a device image (the engine then refuses to start SYCL).
    # Flag spelling depends on the compiler/plugin version -- check the vendor plugin documentation; the flags are passed through unchanged.
    set(NF_SYCL_FORCE OFF CACHE BOOL "Treat the C++ compiler as SYCL-capable (-fsycl) even if its name is not an Intel one")
    set(NF_SYCL_EXTRA_FLAGS "" CACHE STRING "Extra flags for SYCL compile AND link (e.g. -fsycl-targets=... for NVIDIA/AMD)")
    if(NF_SYCL_FORCE OR CMAKE_CXX_COMPILER MATCHES "(icx|icpx|icx-cl|dpcpp)(\\.exe)?$" OR
       CMAKE_CXX_COMPILER_ID MATCHES "IntelLLVM|Intel")
        add_compile_options(-fsycl)
        set(_nf_sycl_extra_list "")
        if(NF_SYCL_EXTRA_FLAGS)
            separate_arguments(_nf_sycl_extra_list NATIVE_COMMAND "${NF_SYCL_EXTRA_FLAGS}")
            add_compile_options(${_nf_sycl_extra_list})
        endif()
        if(CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
            # icx-cl: CMake expands <LINK_FLAGS> AFTER the first "/link", so add_link_options(-fsycl) would hand -fsycl to link.exe
            # instead of the driver. The driver then never runs the SYCL offload link and the executable contains NO device images
            # (symptom: sycl::get_kernel_ids() is empty, tests crash with 0xC0000005 in sycl9.dll). -fsycl must come before the
            # object files, i.e. go into the link rules themselves.
            foreach(_nf_rule CMAKE_CXX_LINK_EXECUTABLE CMAKE_CXX_CREATE_SHARED_LIBRARY CMAKE_CXX_CREATE_SHARED_MODULE)
                if(DEFINED ${_nf_rule} AND NOT "${${_nf_rule}}" MATCHES "-fsycl")
                    string(REPLACE "<OBJECTS>" "-fsycl ${NF_SYCL_EXTRA_FLAGS} <OBJECTS>" ${_nf_rule} "${${_nf_rule}}")
                endif()
            endforeach()
        else()
            add_link_options(-fsycl ${_nf_sycl_extra_list})
        endif()
        add_compile_definitions(_HAS_CXX23=0)
        set(_sycl_available ON)
    endif()

    if(NOT _sycl_available)
        message(WARNING "NF_USE_SYCL=ON but no usable Intel SYCL toolchain was detected...")
        set(NF_USE_SYCL OFF)
    else()
        add_compile_definitions(NF_USE_SYCL)
        message(STATUS "  SYCL toolchain  : enabled (manual flags, bypassing IntelSYCLConfig)")
    endif()
endif()

if(NF_USE_ONEMKL)
    find_package(MKL REQUIRED)
    add_compile_definitions(NF_USE_ONEMKL)
endif()

# =============================================================================
# SYCL runtime DLLs (Windows) — auto-copy next to build output
# =============================================================================
# icx-cl/icx/dpcpp don't statically link the SYCL runtime; targets built with
# -fsycl need sycl*.dll (+ svml_dispmd.dll, libmmd.dll, and a few others) to
# be discoverable at process launch. On a machine with a full oneAPI command
# prompt / PATH setup this is already handled, but a plain `Run` from
# Visual Studio / VS Code, or double-clicking the exe in Explorer, won't have
# that PATH — hence "builds fine, DLL not found at launch".
#
# NF_SYCL_RUNTIME_DIR is derived from CMAKE_CXX_COMPILER's own location
# (<oneAPI compiler root>\bin, sibling of icx-cl.exe/icx.exe) rather than a
# hardcoded version path, so this keeps working across oneAPI versions and
# different install locations.
if(WIN32 AND NF_USE_SYCL AND _sycl_available)
    get_filename_component(NF_SYCL_RUNTIME_DIR "${CMAKE_CXX_COMPILER}" DIRECTORY)

    # Every SYCL runtime DLL nanoforge has been observed to need at launch.
    # If a future oneAPI/driver update reports a different missing DLL,
    # add its name here — this list is not derived from anything
    # machine-readable, since oneAPI doesn't expose one.
    set(NF_SYCL_RUNTIME_DLLS
        sycl9.dll        sycl9d.dll        # SYCL runtime (release/debug)
        sycl8.dll         sycl8d.dll        # older oneAPI versions ship these instead
        sycl7.dll         sycl7d.dll        # ...and older still
        svml_dispmd.dll                     # Intel Short Vector Math Library
        libmmd.dll        libmmdd.dll       # Intel math/CRT support (release/debug)
        libiomp5md.dll                      # Intel OpenMP runtime (used alongside /openmp)
        pi_win_proxy_loader.dll             # SYCL plugin-interface proxy loader
        pi_level_zero.dll                   # Level Zero backend plugin
        pi_opencl.dll                       # OpenCL backend plugin
        ur_loader.dll                       # Unified Runtime loader (newer oneAPI)
        ur_adapter_level_zero.dll
        ur_adapter_opencl.dll
        ur_win_proxy_loader.dll
        OpenCL.dll
    )

    function(nf_copy_sycl_runtime_dlls target)
        foreach(dll_name IN LISTS NF_SYCL_RUNTIME_DLLS)
            set(dll_src "${NF_SYCL_RUNTIME_DIR}/${dll_name}")
            # Not every name in the list exists in every oneAPI version —
            # only queue a copy for the ones actually present, so the build
            # doesn't fail trying to copy a nonexistent file.
            if(EXISTS "${dll_src}")
                add_custom_command(TARGET ${target} POST_BUILD
                    COMMAND ${CMAKE_COMMAND} -E copy_if_different
                        "${dll_src}"
                        "$<TARGET_FILE_DIR:${target}>"
                    COMMENT "Copying ${dll_name} next to ${target}"
                    VERBATIM
                )
            endif()
        endforeach()
    endfunction()
else()
    function(nf_copy_sycl_runtime_dlls target)
        # No-op when SYCL isn't enabled — keeps call sites below unconditional.
    endfunction()
endif()

# =============================================================================
# Include paths
# =============================================================================
set(NF_INCLUDE_DIRS
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/include/model
    ${CMAKE_CURRENT_SOURCE_DIR}/include/backend
    ${CMAKE_CURRENT_SOURCE_DIR}/include/api
    ${CMAKE_CURRENT_SOURCE_DIR}/include/agent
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
    if(TARGET SYCL::SYCL)
        target_link_libraries(nanoforge PRIVATE SYCL::SYCL)
    elseif(TARGET IntelSYCL::SYCL)
        target_link_libraries(nanoforge PRIVATE IntelSYCL::SYCL)
    endif()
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

nf_copy_sycl_runtime_dlls(nanoforge)

# =============================================================================
# NanoForge static library (for linking into tools / tests without DLL)
# =============================================================================
add_library(nanoforge_static STATIC
    src/api/nanoforge_api.cpp
)
target_include_directories(nanoforge_static PRIVATE ${NF_INCLUDE_DIRS})
target_compile_definitions(nanoforge_static PRIVATE NF_BUILD_DLL)

if(NF_USE_OPENCL)
    target_compile_definitions(nanoforge_static PRIVATE NF_USE_OPENCL)
    target_link_libraries(nanoforge_static PUBLIC OpenCL::OpenCL)
endif()

if(NF_USE_SYCL)
    target_compile_definitions(nanoforge_static PRIVATE NF_USE_SYCL)
    if(TARGET SYCL::SYCL)
        target_link_libraries(nanoforge_static PUBLIC SYCL::SYCL)
    elseif(TARGET IntelSYCL::SYCL)
        target_link_libraries(nanoforge_static PUBLIC IntelSYCL::SYCL)
    endif()
endif()

if(NF_USE_ONEMKL)
    target_compile_definitions(nanoforge_static PRIVATE NF_USE_ONEMKL)
    target_link_libraries(nanoforge_static PUBLIC MKL::MKL)
endif()

target_link_libraries(nanoforge_static PRIVATE Threads::Threads)

# =============================================================================
# NanoForge agent library (coding-agent loop + sandbox backends)
#
# Kept as its own static library rather than folded into nanoforge_static:
# it depends on neither the transformer/backend code nor NF_BUILD_DLL, and
# keeping it separate means tools/tests that don't need the agent loop
# (e.g. the existing test_*.cpp binaries) don't pull in Hyper-V/Podman
# platform code or its extra link libraries at all.
# =============================================================================
add_library(nanoforge_agent STATIC
    src/agent/tiny_json.cpp
    src/agent/agent_config.cpp
    src/agent/tool_protocol.cpp
    src/agent/sandbox.cpp
    src/agent/sandbox_factory.cpp
    src/agent/agent_loop.cpp
)
target_include_directories(nanoforge_agent PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/include/model
    ${CMAKE_CURRENT_SOURCE_DIR}/include/backend
    ${CMAKE_CURRENT_SOURCE_DIR}/include/api
    ${CMAKE_CURRENT_SOURCE_DIR}/include/agent
)
target_link_libraries(nanoforge_agent PRIVATE Threads::Threads)

if(NF_AGENT_USE_PODMAN)
    target_sources(nanoforge_agent PRIVATE src/agent/sandbox_podman.cpp)
    target_compile_definitions(nanoforge_agent PUBLIC NF_AGENT_USE_PODMAN)
endif()

if(NF_AGENT_USE_HYPERV)
    target_sources(nanoforge_agent PRIVATE src/agent/sandbox_hyperv.cpp)
    target_compile_definitions(nanoforge_agent PUBLIC NF_AGENT_USE_HYPERV)
    # computecore.lib / shlwapi.lib ship with the Windows SDK (no separate
    # NuGet/vcpkg package needed) — just need the SDK's lib dir on the
    # linker path, which CMake's default Visual Studio generator already
    # sets up. computecore.h itself needs a reasonably recent SDK (the
    # HCS v2 schema targeted here matches Windows 11 24H2 / Server 2022+
    # headers — see the schema-version comment in sandbox_hyperv.cpp).
    target_link_libraries(nanoforge_agent PRIVATE computecore.lib shlwapi.lib)
endif()

if(NOT NF_AGENT_USE_PODMAN AND NOT NF_AGENT_USE_HYPERV)
    message(STATUS
        "Neither NF_AGENT_USE_PODMAN nor NF_AGENT_USE_HYPERV is enabled: "
        "'nf_cli agent' will build but can only run with sandbox_backend=none "
        "(i.e. it cannot actually execute tool calls). Enable the backend "
        "matching your platform to use the coding-agent loop for real.")
endif()

# =============================================================================
# CLI Tool: nf_cli
# =============================================================================
if(NF_BUILD_TOOLS)
    add_executable(nf_cli tools/nf_cli.cpp)
    target_include_directories(nf_cli PRIVATE ${NF_INCLUDE_DIRS})
    target_compile_definitions(nf_cli PRIVATE NF_BUILD_DLL)
    if(NF_USE_OPENCL)
        target_compile_definitions(nf_cli PRIVATE NF_USE_OPENCL)
    endif()
    if(NF_USE_SYCL)
        target_compile_definitions(nf_cli PRIVATE NF_USE_SYCL)
    endif()
    target_link_libraries(nf_cli PRIVATE nanoforge_static nanoforge_agent Threads::Threads)
    if(WIN32)
        target_compile_definitions(nf_cli PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
    endif()
    nf_copy_sycl_runtime_dlls(nf_cli)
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
    add_executable(test_gpt2_pretokenizer tests/test_gpt2_pretokenizer.cpp)
    add_executable(test_kv_cache_quant tests/test_kv_cache_quant.cpp)
    add_executable(test_flash_attention tests/test_flash_attention.cpp)
    add_executable(test_batch tests/test_batch.cpp)
    add_executable(test_moe tests/test_moe.cpp)        # MoE routing/experts vs reference; dense equivalence
    add_executable(test_draft_model tests/test_draft_model.cpp) # draft-model speculative decoding (library)
    add_executable(test_draft_api tests/test_draft_api.cpp)     # nf_set_draft_model (C API)
    add_executable(test_hf_loader tests/test_hf_loader.cpp)    # native safetensors loader: parser, header validation, config
    add_executable(test_numa tests/test_numa.cpp)      # NUMA topology/plan/sticky scheduler (runs on 1-node machines too)
    add_executable(test_speculative tests/test_speculative.cpp)
    add_executable(test_chat tests/test_chat.cpp)
    add_executable(test_fast_paths tests/test_fast_paths.cpp)
    add_executable(test_quant tests/test_quant.cpp)
    add_executable(bench_int8_dot tests/bench_int8_dot.cpp)     # experiment: integer dot products vs the fused float kernel
    add_executable(bench_qgemm tests/bench_qgemm.cpp)           # --full prints the Phase-1/3 benchmark tables; default = smoke run
    add_executable(gpu_packed_test tests/gpu_packed_test.cpp) # packed-decode GPU GEMM prototype: default mode = host emulation; opencl/sycl modes on devices
    add_executable(gpu_validate tests/gpu_validate.cpp)       # run per backend: gpu_validate cpu|opencl|sycl
    add_executable(test_qformat tests/test_qformat.cpp)   # D1-D7 quantised-format defect suite (see tests/run_qformat_ci.sh)
    if(NF_AGENT_USE_HYPERV)
        add_executable(hcs_probe tests/hcs_probe.cpp)
        # newvm_probe supersedes hcs_probe's approach: it exercises the
        # New-VM/Start-VM/Invoke-Command/Copy-VMFile sequence that
        # sandbox_hyperv.cpp's create()/exec()/write_file()/read_file()
        # now actually use, after the raw-HCS approach was abandoned
        # (confirmed by hand: an HCS-only compute system is invisible to
        # VMMS, and PowerShell Direct -- which exec() needs for a full
        # Windows guest -- requires a VMMS-registered VM). hcs_probe is
        # left in place for reference/comparison rather than deleted.
        # Needs no HCS libs at all (shlwapi/user32 only, declared via
        # #pragma comment in the .cpp itself, same convention hcs_probe
        # uses -- no target_link_libraries needed here).
        add_executable(newvm_probe tests/newvm_probe.cpp)
    endif()

    set(NF_TEST_TARGETS
        test_tensor test_ops test_model test_api test_tokenizer test_gpt2_pretokenizer test_kv_cache_quant test_flash_attention test_batch test_moe test_hf_loader test_numa test_draft_model test_draft_api test_speculative test_chat test_fast_paths test_quant test_qformat gpu_validate gpu_packed_test bench_qgemm bench_int8_dot)

    # OpenCL kernel/dispatch numerics (gemm, GEMV, fused attention). Only
    # built when the OpenCL backend is enabled; reports SKIPPED (exit 77)
    # instead of failing on machines with no usable OpenCL device.
    if(NF_USE_OPENCL)
        add_executable(test_opencl_backend tests/test_opencl_backend.cpp)
        list(APPEND NF_TEST_TARGETS test_opencl_backend)
        add_executable(test_gemm_nt tests/test_gemm_nt.cpp)         # opt-in OpenCL A*B^T kernel (NF_GPU_GEMM=v2); --bench times it
        list(APPEND NF_TEST_TARGETS test_gemm_nt)
    endif()

    foreach(tgt ${NF_TEST_TARGETS})
        target_include_directories(${tgt} PRIVATE ${NF_INCLUDE_DIRS})
        if(NF_USE_OPENCL)
            target_compile_definitions(${tgt} PRIVATE NF_USE_OPENCL)
        endif()
        if(NF_USE_SYCL)
            target_compile_definitions(${tgt} PRIVATE NF_USE_SYCL)
        endif()
        target_link_libraries(${tgt} PRIVATE nanoforge_static Threads::Threads)
        add_test(NAME ${tgt} COMMAND ${tgt})
        nf_copy_sycl_runtime_dlls(${tgt})
    endforeach()

    if(NF_USE_OPENCL)
        set_tests_properties(test_opencl_backend PROPERTIES
            SKIP_RETURN_CODE 77
            LABELS "gpu;opencl")
        set_tests_properties(test_gemm_nt PROPERTIES SKIP_RETURN_CODE 77 LABELS "gpu;opencl")
    endif()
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
message(STATUS "  Agent (Podman) : ${NF_AGENT_USE_PODMAN}")
message(STATUS "  Agent (Hyper-V): ${NF_AGENT_USE_HYPERV}")
message(STATUS "======================================")

# =============================================================================
# Optional LTO — must run AFTER the targets exist (it used to run before them,
# which made NF_ENABLE_LTO=ON fail at configure time).
# =============================================================================
if(NF_ENABLE_LTO AND NOT CMAKE_BUILD_TYPE STREQUAL "Debug")
    cmake_policy(SET CMP0069 NEW)
    foreach(tgt nanoforge nanoforge_static nf_cli)
        if(TARGET ${tgt})
            set_property(TARGET ${tgt} PROPERTY INTERPROCEDURAL_OPTIMIZATION TRUE)
        endif()
    endforeach()
endif()
