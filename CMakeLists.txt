cmake_minimum_required(VERSION 3.17)
project(lofi-ai VERSION 0.1 LANGUAGES CXX)

if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_CXX_COMPILER_VERSION VERSION_LESS 14)
    message(FATAL_ERROR "lofi-ai needs g++ 14 or newer. If it is installed, add -DCMAKE_CXX_COMPILER=g++-14")
endif()

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED True)
# Without -fno-math-errno, std::sqrt() of a negative number has to set errno, which nothing here reads. The compiler
# then can't use vector instructions for it, and Adam was 4 times slower on x86.
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fopenmp -fno-math-errno")
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

set(LOFI_INCLUDE_DIR ${PROJECT_SOURCE_DIR})

set(ARCH ${CMAKE_SYSTEM_PROCESSOR})
find_package(OpenBLAS REQUIRED)

set(INCLUDE_DIRS ${LOFI_INCLUDE_DIR} ${OpenBLAS_INCLUDE_DIRS})
add_definitions(-DPROJECT_SOURCE_DIR="${PROJECT_SOURCE_DIR}")

# Programs that use the GPU link to lofi_cuda. It only exists if there is an nvcc that supports C++23. The
# kernels are compiled for one kind of GPU, for example 87 for an Orin, and by default for the one that is here.
find_package(CUDAToolkit 13.3 QUIET)
if(CUDAToolkit_FOUND AND TARGET CUDA::cublas)
    set(LOFI_GPU native)
    if(DEFINED ENV{CUDAARCHS})
        set(LOFI_GPU sm_$ENV{CUDAARCHS})
    endif()
    set(LOFI_GPU ${LOFI_GPU} CACHE STRING "The GPU to compile kernels for, like sm_87 or native")

    # Compiles the kernels in SOURCE to the file OUTPUT, with a target called NAME
    file(GLOB_RECURSE KERNEL_SOURCES CONFIGURE_DEPENDS ${PROJECT_SOURCE_DIR}/lofi/shared/*.hpp ${PROJECT_SOURCE_DIR}/lofi/cuda/*.cu)
    function(add_kernels NAME SOURCE OUTPUT)
        add_custom_command(OUTPUT ${OUTPUT}
            COMMAND ${CUDAToolkit_NVCC_EXECUTABLE} -std=c++23 -arch=${LOFI_GPU} -ccbin ${CMAKE_CXX_COMPILER}
                --expt-relaxed-constexpr -Werror all-warnings -I${LOFI_INCLUDE_DIR}
                -fatbin ${SOURCE} -o ${OUTPUT}
            DEPENDS ${SOURCE} ${KERNEL_SOURCES} ${ARGN}
            VERBATIM
        )
        add_custom_target(${NAME} DEPENDS ${OUTPUT})
    endfunction()

    set(KERNELS ${PROJECT_BINARY_DIR}/kernels.fatbin)
    add_kernels(kernels ${PROJECT_SOURCE_DIR}/lofi/cuda/kernels.cu ${KERNELS})
    add_library(lofi_cuda INTERFACE)
    add_dependencies(lofi_cuda kernels)
    target_compile_definitions(lofi_cuda INTERFACE LOFI_KERNELS="${KERNELS}")
    target_link_libraries(lofi_cuda INTERFACE CUDA::cublas CUDA::cudart)
else()
    message(STATUS "Building without the GPU, because there is no nvcc 13.3 or newer, or no cuBLAS")
endif()

enable_testing()

add_subdirectory(benchmark)
add_subdirectory(examples)
add_subdirectory(test)

option(ENABLE_BOUNDS_CHECK "Enable bounds checking" OFF)

if(ENABLE_BOUNDS_CHECK)
    add_compile_definitions(BOUNDS_CHECK)
endif()