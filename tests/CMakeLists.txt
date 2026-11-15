# Catch2 v3: use the system package if present, otherwise fetch it.
find_package(Catch2 3 QUIET)
if(NOT Catch2_FOUND)
    include(FetchContent)
    FetchContent_Declare(Catch2
        GIT_REPOSITORY https://github.com/catchorg/Catch2.git
        GIT_TAG v3.5.4)
    FetchContent_MakeAvailable(Catch2)
    list(APPEND CMAKE_MODULE_PATH ${catch2_SOURCE_DIR}/extras)
endif()

add_executable(hftsim_tests
    test_endian.cpp
    test_itch_wire.cpp
    test_itch_parser.cpp
    test_flat_map.cpp
    test_order_book.cpp
    test_generator.cpp
    test_simulator.cpp
    test_strategy.cpp
    test_queue_maker.cpp
)
target_link_libraries(hftsim_tests PRIVATE hftsim Catch2::Catch2WithMain)

include(Catch)
catch_discover_tests(hftsim_tests)
