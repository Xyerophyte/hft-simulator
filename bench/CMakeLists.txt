add_executable(bench_replay bench_replay.cpp)
target_link_libraries(bench_replay PRIVATE hftsim)

# Micro-benchmarks need Google Benchmark; skip them quietly if it is absent.
find_package(benchmark QUIET)
if(benchmark_FOUND)
    add_executable(bench_micro bench_micro.cpp)
    target_link_libraries(bench_micro PRIVATE hftsim benchmark::benchmark benchmark::benchmark_main)
else()
    message(STATUS "Google Benchmark not found: bench_micro will not be built")
endif()
