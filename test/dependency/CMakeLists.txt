# A project that uses lofi-ai, see use_as_dependency in ../CMakeLists.txt
cmake_minimum_required(VERSION 3.21)
project(program LANGUAGES CXX)

add_subdirectory(../.. lofi-ai)

add_executable(program program.cpp)
target_link_libraries(program PRIVATE lofi::ai)

# Only the library, without its tests and examples
if(TARGET test_tensor OR TARGET gpt)
    message(FATAL_ERROR "This project also got the programs of lofi-ai")
endif()
