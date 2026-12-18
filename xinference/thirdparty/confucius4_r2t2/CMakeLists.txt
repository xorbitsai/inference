cmake_minimum_required(VERSION 3.18)
project(confucius_r2t2_native LANGUAGES CXX)

# Adapted from NetEase Youdao Confucius4-R2T2 (Apache-2.0).
# See UPSTREAM.txt for the llama.cpp revision matching this extension.
set(LLAMA_CPP_DIR "" CACHE PATH "Path to the llama.cpp source tree")
if(NOT EXISTS "${LLAMA_CPP_DIR}/tools/mtmd/mtmd-helper-common.h")
    message(FATAL_ERROR "Set LLAMA_CPP_DIR to the pinned llama.cpp source tree")
endif()

# Keep the extension and its libraries relocatable outside the Python package.
set(CMAKE_BUILD_WITH_INSTALL_RPATH ON)
set(CMAKE_INSTALL_RPATH "$ORIGIN")
set(BUILD_SHARED_LIBS ON CACHE BOOL "" FORCE)
set(LLAMA_BUILD_COMMON OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_MTMD ON CACHE BOOL "" FORCE)

add_subdirectory("${LLAMA_CPP_DIR}" llama_cpp EXCLUDE_FROM_ALL)

find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
find_package(pybind11 CONFIG REQUIRED)

pybind11_add_module(qwen3asr_native native_ext.cpp)
target_compile_features(qwen3asr_native PRIVATE cxx_std_17)
target_include_directories(qwen3asr_native PRIVATE
    "${LLAMA_CPP_DIR}/include"
    "${LLAMA_CPP_DIR}/tools/mtmd"
)
target_link_libraries(qwen3asr_native PRIVATE mtmd llama)

set_target_properties(qwen3asr_native PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/native"
    INSTALL_RPATH "$ORIGIN/../bin"
)
