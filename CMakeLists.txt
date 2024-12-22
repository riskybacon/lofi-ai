cmake_minimum_required(VERSION 3.10)

option(BUILD_WITH_CUDA "Enable building with CUDA support" ON)

if(BUILD_WITH_CUDA)
    project(lofi-ai VERSION 0.1 LANGUAGES CXX CUDA)
    if (CMAKE_CUDA_COMPILER)
        message(STATUS "Building with CUDA support.")
    else()
        message(WARNING "CUDA enabled but not found. Building without CUDA support.")
    endif()
else()
    project(lofi-ai VERSION 0.1 LANGUAGES CXX)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED True)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED True)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fopenmp")
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

set(LOFI_INCLUDE_DIR ${PROJECT_SOURCE_DIR})

set(ARCH ${CMAKE_SYSTEM_PROCESSOR})
find_package(OpenBLAS REQUIRED)

set(INCLUDE_DIRS ${LOFI_INCLUDE_DIR} ${OpenBLAS_INCLUDE_DIRS} ${CUDA_INCLUDE_DIRS})
add_definitions(-DPROJECT_SOURCE_DIR="${PROJECT_SOURCE_DIR}")

enable_testing()

add_subdirectory(examples)
add_subdirectory(test)

option(ENABLE_BOUNDS_CHECK "Enable bounds checking" OFF)

if(ENABLE_BOUNDS_CHECK)
    add_compile_definitions(BOUNDS_CHECK)
endif()