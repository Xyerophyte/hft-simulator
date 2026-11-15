cmake_minimum_required(VERSION 3.22)

project(hftsim VERSION 0.1.0 DESCRIPTION "ITCH order book and market-making backtester" LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(HFTSIM_BUILD_TESTS "Build the unit tests" ON)
option(HFTSIM_BUILD_BENCH "Build the benchmarks" ON)
option(HFTSIM_WERROR "Treat compiler warnings as errors" ON)
option(HFTSIM_NATIVE "Optimise Release builds for this machine's CPU (-march=native)" ON)
set(HFTSIM_SANITIZE "" CACHE STRING "Sanitizers to enable, e.g. address,undefined")

# --- compile options shared by every target ---------------------------------
add_library(hftsim_options INTERFACE)
target_compile_options(hftsim_options INTERFACE
    -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wsign-conversion
    -Wold-style-cast -Wnon-virtual-dtor -Woverloaded-virtual -Wcast-align)
if(HFTSIM_WERROR)
    target_compile_options(hftsim_options INTERFACE -Werror)
endif()
if(HFTSIM_NATIVE AND CMAKE_BUILD_TYPE STREQUAL "Release")
    target_compile_options(hftsim_options INTERFACE -march=native)
endif()
if(HFTSIM_SANITIZE)
    target_compile_options(hftsim_options INTERFACE -fsanitize=${HFTSIM_SANITIZE} -fno-omit-frame-pointer -fno-sanitize-recover=all)
    target_link_options(hftsim_options INTERFACE -fsanitize=${HFTSIM_SANITIZE})
endif()

# --- library ----------------------------------------------------------------
add_library(hftsim STATIC
    src/itch/generator.cpp
    src/sim/simulator.cpp
    src/sim/report.cpp
    src/strategy/market_maker.cpp
    src/strategy/queue_maker.cpp
)
target_include_directories(hftsim PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(hftsim PUBLIC hftsim_options)

# --- command-line tools -----------------------------------------------------
foreach(app itch_gen itch_stats itch_split book_replay backtest)
    add_executable(${app} apps/${app}.cpp)
    target_link_libraries(${app} PRIVATE hftsim)
endforeach()

# --- tests ------------------------------------------------------------------
if(HFTSIM_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()

# --- benchmarks -------------------------------------------------------------
if(HFTSIM_BUILD_BENCH)
    add_subdirectory(bench)
endif()
