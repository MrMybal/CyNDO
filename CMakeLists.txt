cmake_minimum_required(VERSION 3.23)

project(CyNDO
    VERSION 0.1.0
    DESCRIPTION "Cy Neural Deformable Optimizer - Real-time iterative neural physics optimizer (C++20 + Slang + Vulkan 1.3/1.4)"
    LANGUAGES C CXX
)

option(CYNDO_ENABLE_VULKAN     "Build Vulkan 1.3/1.4 + Slang runtime (cyndo_vk)"          ON)
option(CYNDO_EMBED_SPIRV       "Embed compiled SPIR-V in cyndo_vk"                        ON)
option(CYNDO_BUILD_TESTS       "Build CPU and Vulkan test suites"                         ${PROJECT_IS_TOP_LEVEL})
option(CYNDO_BUILD_BENCHMARKS  "Build benchmark executable (cyndo-bench)"                 ${PROJECT_IS_TOP_LEVEL})
option(CYNDO_BUILD_CLI         "Build training CLI executable (cyndo-train)"              ${PROJECT_IS_TOP_LEVEL})
option(CYNDO_WARNINGS_AS_ERRORS "Treat compiler warnings as errors on CyNDO targets"      OFF)

set(CYNNL_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../CyNNL" CACHE PATH "Path to CyNNL 0.4.0 source directory (optional if find_package(CyNNL) succeeds)")

if(PROJECT_IS_TOP_LEVEL)
    set(CMAKE_CXX_STANDARD 20)
    set(CMAKE_CXX_STANDARD_REQUIRED ON)
    set(CMAKE_CXX_EXTENSIONS OFF)
    set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
endif()

# ---------------------------------------------------------------------------
# Resolve CyNNL 0.4.0 (sole internal dependency)
# ---------------------------------------------------------------------------
if(NOT TARGET cynnl::core)
    if(CYNNL_DIR AND EXISTS "${CYNNL_DIR}/CMakeLists.txt")
        set(CYNNL_ENABLE_VULKAN ${CYNDO_ENABLE_VULKAN} CACHE BOOL "" FORCE)
        set(CYNNL_BUILD_TESTS OFF CACHE BOOL "" FORCE)
        set(CYNNL_BUILD_BENCHMARKS OFF CACHE BOOL "" FORCE)
        set(CYNNL_INSTALL OFF CACHE BOOL "" FORCE)
        add_subdirectory("${CYNNL_DIR}" "${CMAKE_BINARY_DIR}/_cynnl" EXCLUDE_FROM_ALL)
    else()
        find_package(CyNNL 0.4 CONFIG REQUIRED)
    endif()
endif()

# ---------------------------------------------------------------------------
# Warning flags helper (private to CyNDO targets)
# ---------------------------------------------------------------------------
function(cyndo_configure_target target_name)
    target_compile_features(${target_name} PUBLIC cxx_std_20)
    if(MSVC)
        target_compile_options(${target_name} PRIVATE /W4 /permissive- /Zc:__cplusplus)
        if(CYNDO_WARNINGS_AS_ERRORS)
            target_compile_options(${target_name} PRIVATE /WX)
        endif()
    else()
        target_compile_options(${target_name} PRIVATE -Wall -Wextra -Wpedantic)
        if(CYNDO_WARNINGS_AS_ERRORS)
            target_compile_options(${target_name} PRIVATE -Werror)
        endif()
    endif()
endfunction()

# ---------------------------------------------------------------------------
# cyndo_core (ALIAS cyndo::core): 100% pure C++20, zero Vulkan
# ---------------------------------------------------------------------------
add_library(cyndo_core STATIC
    src/core/topology.cpp
    src/core/colliders.cpp
    src/core/spatial_hash.cpp
    src/core/energies.cpp
    src/core/ccd.cpp
    src/core/gnn.cpp
    src/core/serializer.cpp
    src/core/baselines.cpp
    src/core/session.cpp
    src/core/scenes.cpp
    src/core/grad_check.cpp
)
add_library(cyndo::core ALIAS cyndo_core)

target_include_directories(cyndo_core
    PUBLIC
        $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
)
target_link_libraries(cyndo_core PUBLIC cynnl::core)
cyndo_configure_target(cyndo_core)

# ---------------------------------------------------------------------------
# cyndo_vk (ALIAS cyndo::vk): Vulkan 1.3/1.4 + Slang runtime (optional)
# ---------------------------------------------------------------------------
if(CYNDO_ENABLE_VULKAN)
    add_subdirectory(src/vk)
endif()

# ---------------------------------------------------------------------------
# cyndo_train (ALIAS cyndo::train): Self-supervised trainer (CPU + optional GPU)
# ---------------------------------------------------------------------------
add_library(cyndo_train STATIC
    src/train/trainer.cpp
)
add_library(cyndo::train ALIAS cyndo_train)

target_include_directories(cyndo_train
    PUBLIC
        $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
)
target_link_libraries(cyndo_train PUBLIC cyndo::core)
if(CYNDO_ENABLE_VULKAN)
    target_sources(cyndo_train PRIVATE src/vk/trainer_gpu.cpp)
    target_link_libraries(cyndo_train PUBLIC cyndo::vk cynnl::vk_headless)
    target_compile_definitions(cyndo_train PUBLIC CYNDO_HAS_VULKAN=1)
else()
    target_compile_definitions(cyndo_train PUBLIC CYNDO_HAS_VULKAN=0)
endif()
cyndo_configure_target(cyndo_train)

# ---------------------------------------------------------------------------
# CLI: cyndo-train
# ---------------------------------------------------------------------------
if(CYNDO_BUILD_CLI)
    add_executable(cyndo-train src/train/cli_main.cpp)
    target_link_libraries(cyndo-train PRIVATE cyndo::train)
    if(CYNDO_ENABLE_VULKAN)
        target_link_libraries(cyndo-train PRIVATE cynnl::vk_headless)
    endif()
    cyndo_configure_target(cyndo-train)
endif()

# ---------------------------------------------------------------------------
# Tests & Benchmarks
# ---------------------------------------------------------------------------
if(CYNDO_BUILD_TESTS)
    enable_testing()

    add_executable(cyndo-tests-cpu tests/test_cpu.cpp)
    target_link_libraries(cyndo-tests-cpu PRIVATE cyndo::core cyndo::train)
    cyndo_configure_target(cyndo-tests-cpu)
    add_test(NAME cyndo-tests-cpu COMMAND cyndo-tests-cpu)

    if(CYNDO_ENABLE_VULKAN)
        add_executable(cyndo-tests-vulkan tests/test_vulkan.cpp)
        target_link_libraries(cyndo-tests-vulkan PRIVATE cyndo::vk cyndo::train cynnl::vk_headless)
        cyndo_configure_target(cyndo-tests-vulkan)
        add_test(NAME cyndo-tests-vulkan COMMAND cyndo-tests-vulkan)
    endif()
endif()

if(CYNDO_BUILD_BENCHMARKS)
    add_executable(cyndo-bench bench/bench_cyndo.cpp)
    target_link_libraries(cyndo-bench PRIVATE cyndo::core cyndo::train)
    if(CYNDO_ENABLE_VULKAN)
        target_link_libraries(cyndo-bench PRIVATE cyndo::vk cynnl::vk_headless)
    endif()
    cyndo_configure_target(cyndo-bench)
endif()
