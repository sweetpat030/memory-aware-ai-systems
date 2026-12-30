cmake_minimum_required(VERSION 3.20)
project(cxl_kv_cache_sim LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

enable_testing()

function(apply_strict_warnings target_name)
    target_compile_features(${target_name} PRIVATE cxx_std_17)
    if(MSVC)
        target_compile_options(${target_name} PRIVATE /W4 /EHsc /utf-8)
    else()
        target_compile_options(${target_name} PRIVATE -Wall -Wextra -Wpedantic)
    endif()
endfunction()

# Phase 2: PagedAttention-inspired C++17 KV Cache Block Manager library
add_library(kv_block_manager STATIC
    cpp/src/kv_block_manager.cpp
)
target_include_directories(kv_block_manager PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/cpp/include
)
apply_strict_warnings(kv_block_manager)

# Phase 2: Interactive / JSON CLI demo
add_executable(kv_block_manager_cli
    cpp/src/block_manager_cli.cpp
)
target_link_libraries(kv_block_manager_cli PRIVATE kv_block_manager)
apply_strict_warnings(kv_block_manager_cli)

# Phase 2: C++17 unit tests (13 test cases covering alloc/free/lookup/LRU/migration/guardrails)
add_executable(test_kv_block_manager
    cpp/tests/test_kv_block_manager.cpp
)
target_link_libraries(test_kv_block_manager PRIVATE kv_block_manager)
apply_strict_warnings(test_kv_block_manager)
add_test(NAME test_kv_block_manager COMMAND test_kv_block_manager)

# Day 1 toolchain smoke test (kept for regression verification)
add_executable(cpp_toolchain_smoke
    cpp/tests/toolchain_smoke.cpp
)
apply_strict_warnings(cpp_toolchain_smoke)
add_test(NAME cpp_toolchain_smoke COMMAND cpp_toolchain_smoke)

# Phase 6: Real host CPU memory & allocator microbenchmark (optimized in Release)
add_executable(cpu_memory_benchmark
    benchmarks/memory_benchmark.cpp
)
target_link_libraries(cpu_memory_benchmark PRIVATE kv_block_manager)
apply_strict_warnings(cpu_memory_benchmark)
if(NOT MSVC)
    target_compile_options(cpu_memory_benchmark PRIVATE $<$<CONFIG:Release>:-O3>)
endif()
