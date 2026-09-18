cmake_minimum_required(VERSION 3.15)
project(rag_cpp)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(libpqxx REQUIRED)
find_package(CURL REQUIRED)
find_package(nlohmann_json CONFIG REQUIRED)

add_executable(rag_cpp src/main.cpp)
target_link_libraries(rag_cpp PRIVATE libpqxx::pqxx CURL::libcurl nlohmann_json::nlohmann_json)

add_executable(ingest src/ingest.cpp)
target_link_libraries(ingest PRIVATE libpqxx::pqxx CURL::libcurl nlohmann_json::nlohmann_json)

add_executable(embed src/embed.cpp)
target_link_libraries(embed PRIVATE libpqxx::pqxx CURL::libcurl nlohmann_json::nlohmann_json)

add_executable(eval src/eval.cpp)
target_link_libraries(eval PRIVATE libpqxx::pqxx CURL::libcurl nlohmann_json::nlohmann_json)

add_executable(server src/server.cpp)
target_link_libraries(server PRIVATE libpqxx::pqxx CURL::libcurl nlohmann_json::nlohmann_json)