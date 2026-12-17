cmake_minimum_required(VERSION 3.22)
project(chronokv VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(CHRONOKV_ENABLE_SANITIZERS "Enable ASan and UBSan on GCC/Clang" ON)
option(CHRONOKV_ENABLE_LLAMA_CPP "Enable llama.cpp GGUF summarization backend when available" ON)

add_library(chronokv_build_opts INTERFACE)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(chronokv_build_opts INTERFACE
        -Wall
        -Wextra
        -Wpedantic
    )
    if(CHRONOKV_ENABLE_SANITIZERS)
        target_compile_options(chronokv_build_opts INTERFACE
            -fsanitize=address,undefined
            -fno-omit-frame-pointer
        )
        target_link_options(chronokv_build_opts INTERFACE
            -fsanitize=address,undefined
        )
    endif()
endif()

find_package(RocksDB CONFIG QUIET)
if(TARGET RocksDB::rocksdb)
    set(CHRONOKV_ROCKSDB_TARGET RocksDB::rocksdb)
else()
    find_package(PkgConfig QUIET)
    if(PkgConfig_FOUND)
        pkg_check_modules(ROCKSDB QUIET IMPORTED_TARGET rocksdb)
    endif()
    if(TARGET PkgConfig::ROCKSDB)
        set(CHRONOKV_ROCKSDB_TARGET PkgConfig::ROCKSDB)
    else()
        find_package(Threads REQUIRED)
        find_path(ROCKSDB_INCLUDE_DIR NAMES rocksdb/db.h REQUIRED)
        find_library(ROCKSDB_LIBRARY NAMES rocksdb REQUIRED)
        add_library(RocksDB::rocksdb UNKNOWN IMPORTED)
        set_target_properties(RocksDB::rocksdb PROPERTIES
            IMPORTED_LOCATION "${ROCKSDB_LIBRARY}"
            INTERFACE_INCLUDE_DIRECTORIES "${ROCKSDB_INCLUDE_DIR}"
            INTERFACE_LINK_LIBRARIES "Threads::Threads"
        )
        set(CHRONOKV_ROCKSDB_TARGET RocksDB::rocksdb)
    endif()
endif()

find_path(HNSWLIB_INCLUDE_DIR NAMES hnswlib/hnswlib.h)
if(NOT HNSWLIB_INCLUDE_DIR)
    include(FetchContent)
    FetchContent_Declare(
        hnswlib
        GIT_REPOSITORY https://github.com/nmslib/hnswlib.git
        GIT_TAG v0.8.0
        GIT_SHALLOW TRUE
    )
    FetchContent_GetProperties(hnswlib)
    if(NOT hnswlib_POPULATED)
        FetchContent_Populate(hnswlib)
    endif()
    set(HNSWLIB_INCLUDE_DIR "${hnswlib_SOURCE_DIR}")
endif()

set(CHRONOKV_HAS_LLAMA_CPP 0)
if(CHRONOKV_ENABLE_LLAMA_CPP)
    find_path(LLAMA_INCLUDE_DIR NAMES llama.h PATH_SUFFIXES llama)
    find_library(LLAMA_LIBRARY NAMES llama PATH_SUFFIXES llama)
    if(LLAMA_INCLUDE_DIR AND LLAMA_LIBRARY)
        find_library(GGML_LIBRARY NAMES ggml PATH_SUFFIXES llama)
        set(CHRONOKV_HAS_LLAMA_CPP 1)
        message(STATUS "ChronoKV: llama.cpp enabled (${LLAMA_LIBRARY})")
    else()
        message(STATUS "ChronoKV: llama.cpp not found; building with extractive fallback summarizer")
    endif()
endif()

add_library(chronokv STATIC
    src/codec.cpp
    src/merge_operator.cpp
    src/bm25.cpp
    src/vector_index.cpp
    src/hybrid_search.cpp
    src/compaction_filter.cpp
    src/simhash.cpp
    src/consolidator.cpp
    src/db.cpp
)
target_include_directories(chronokv PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_include_directories(chronokv SYSTEM PRIVATE
    ${HNSWLIB_INCLUDE_DIR}
)
target_compile_definitions(chronokv PRIVATE
    CHRONOKV_HAS_LLAMA_CPP=${CHRONOKV_HAS_LLAMA_CPP}
)
target_link_libraries(chronokv
    PUBLIC ${CHRONOKV_ROCKSDB_TARGET}
    PRIVATE chronokv_build_opts
)
if(CHRONOKV_HAS_LLAMA_CPP)
    target_include_directories(chronokv SYSTEM PRIVATE
        ${LLAMA_INCLUDE_DIR}
    )
    target_link_libraries(chronokv PRIVATE ${LLAMA_LIBRARY})
    if(GGML_LIBRARY)
        target_link_libraries(chronokv PRIVATE ${GGML_LIBRARY})
    endif()
endif()

add_executable(chronokv_cli
    cli/main.cpp
)
target_link_libraries(chronokv_cli
    PRIVATE chronokv chronokv_build_opts
)

add_executable(chronokv_bench
    benchmarks/chronokv_bench.cpp
)
target_include_directories(chronokv_bench SYSTEM PRIVATE
    ${HNSWLIB_INCLUDE_DIR}
)
target_link_libraries(chronokv_bench
    PRIVATE chronokv chronokv_build_opts
)

include(CTest)
if(BUILD_TESTING)
    find_package(GTest REQUIRED)
    add_executable(chronokv_tests
        tests/codec_test.cpp
        tests/merge_operator_test.cpp
        tests/bm25_test.cpp
        tests/vector_index_test.cpp
        tests/hybrid_search_test.cpp
        tests/compaction_filter_test.cpp
        tests/simhash_test.cpp
        tests/consolidator_test.cpp
        tests/db_test.cpp
    )
    target_link_libraries(chronokv_tests
        PRIVATE chronokv GTest::gtest_main chronokv_build_opts
    )
    include(GoogleTest)
    gtest_discover_tests(chronokv_tests)

    add_executable(chronokv_rss_test
        tests/rss_budget_test.cpp
    )
    target_link_libraries(chronokv_rss_test
        PRIVATE chronokv GTest::gtest_main chronokv_build_opts
    )
endif()
