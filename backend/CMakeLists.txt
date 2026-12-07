cmake_minimum_required(VERSION 3.20)
project(rag_server LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Drogon CONFIG REQUIRED)
find_package(nlohmann_json CONFIG REQUIRED)
find_package(spdlog CONFIG REQUIRED)
find_package(SQLite3 REQUIRED)
find_package(OpenSSL REQUIRED)
find_package(CURL REQUIRED)
find_package(ZLIB REQUIRED)
find_package(GTest CONFIG REQUIRED)

add_library(rag_core STATIC
    src/config/env_config.cpp
    src/rag/model_registry.cpp
    src/rag/gemini_embedder.cpp
    src/rag/gemini_generator.cpp
    src/rag/http_client.cpp
    src/rag/text_splitter.cpp
    src/rag/hnsw_index.cpp
    src/rag/reranker.cpp
    src/rag/state_graph.cpp
    src/storage/sqlite_store.cpp
    src/eval/retrieval_metrics.cpp
    src/eval/eval_runner.cpp
    src/eval/web_tools.cpp
    src/eval/dataset_builder.cpp
    src/services/ingestion_service.cpp
    src/services/extractors.cpp
    src/services/job_queue.cpp
    src/services/kb_builder.cpp
    src/services/rag_service.cpp
)

target_compile_definitions(rag_core PUBLIC
    DROGON_STATIC_DEFINE
    TRANTOR_STATIC_DEFINE
)

target_include_directories(rag_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/hnswlib
    ${SQLite3_INCLUDE_DIRS}
)

target_link_libraries(rag_core PUBLIC
    Drogon::Drogon
    nlohmann_json::nlohmann_json
    spdlog::spdlog
    ${SQLite3_LIBRARIES}
    OpenSSL::SSL
    OpenSSL::Crypto
    CURL::libcurl
    ZLIB::ZLIB
)

add_executable(rag_server
    src/main.cpp
    src/controllers/health_controller.cpp
    src/controllers/model_controller.cpp
    src/controllers/document_controller.cpp
    src/controllers/kb_controller.cpp
    src/controllers/rag_controller.cpp
    src/controllers/eval_controller.cpp
)

target_link_libraries(rag_server PRIVATE rag_core)

enable_testing()
add_executable(rag_tests
    tests/test_main.cpp
    tests/test_text_splitter.cpp
    tests/test_retrieval_metrics.cpp
    tests/test_eval_runner.cpp
    tests/test_state_graph.cpp
    tests/test_hnsw_index.cpp
    tests/test_reranker.cpp
    tests/test_dataset_builder.cpp
    tests/test_kb_builder.cpp
    tests/test_scale_features.cpp
)
target_link_libraries(rag_tests PRIVATE rag_core GTest::gtest GTest::gtest_main)
add_test(NAME rag_tests COMMAND rag_tests)
