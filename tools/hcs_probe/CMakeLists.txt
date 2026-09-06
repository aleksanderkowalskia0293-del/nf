cmake_minimum_required(VERSION 3.20)
project(hcs_probe LANGUAGES CXX)

# Standalone on purpose: this probe has no dependency on NanoForge itself
# (no agent headers, no model code) — it only exercises the raw HCS API,
# so it's kept out of the main CMakeLists.txt entirely rather than added
# as another target there. Point CMake straight at this directory.

if(NOT WIN32)
    message(FATAL_ERROR "hcs_probe only builds on Windows (Host Compute Service API).")
endif()

add_executable(hcs_probe hcs_probe.cpp)
target_compile_features(hcs_probe PRIVATE cxx_std_17)
target_compile_definitions(hcs_probe PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
target_link_libraries(hcs_probe PRIVATE computecore.lib shlwapi.lib user32.lib)

# cmake -B build -G "Visual Studio 18 2026" -A x64
# cmake --build build --config Release