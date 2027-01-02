cmake_minimum_required(VERSION 3.21)
project(lofi-ai VERSION 0.1 LANGUAGES CXX)

if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_CXX_COMPILER_VERSION VERSION_LESS 14)
    message(FATAL_ERROR "lofi-ai needs g++ 14 or newer. If it is installed, add -DCMAKE_CXX_COMPILER=g++-14")
endif()

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED True)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Programs link to lofi::ai, also the ones of other projects. It is only headers, and what they need.
find_package(OpenBLAS REQUIRED)
add_library(lofi_ai INTERFACE)
add_library(lofi::ai ALIAS lofi_ai)
target_include_directories(lofi_ai INTERFACE ${PROJECT_SOURCE_DIR} ${OpenBLAS_INCLUDE_DIRS})
target_link_libraries(lofi_ai INTERFACE ${OpenBLAS_LIBRARIES})
target_compile_features(lofi_ai INTERFACE cxx_std_23)
# Without -fno-math-errno, std::sqrt() of a negative number has to set errno, which nothing here reads. The compiler
# then can't use vector instructions for it, and Adam was 4 times slower on x86.
target_compile_options(lofi_ai INTERFACE -fopenmp -fno-math-errno)
target_link_options(lofi_ai INTERFACE -fopenmp)

# Programs that use the GPU link to lofi::cuda instead. It only exists if there is an nvcc that supports C++23. The
# kernels are compiled for one kind of GPU, for example 87 for an Orin, and by default for the one that is here.
find_package(CUDAToolkit 13.3 QUIET)
if(CUDAToolkit_FOUND AND TARGET CUDA::cublas)
    set(LOFI_GPU native)
    if(DEFINED ENV{CUDAARCHS})
        set(LOFI_GPU sm_$ENV{CUDAARCHS})
    endif()
    set(LOFI_GPU ${LOFI_GPU} CACHE STRING "The GPU to compile kernels for, like sm_87 or native")

    # An H100 also has instructions that no later GPU understands. nvcc only knows them with another name for it.
    set(GPU_VERSION ${LOFI_GPU})
    if(LOFI_GPU STREQUAL native)
        execute_process(COMMAND nvidia-smi --query-gpu=compute_cap --format=csv,noheader
            OUTPUT_VARIABLE GPU_VERSION ERROR_QUIET)
    endif()

    # Compiles the kernels in SOURCE to the file OUTPUT, with a target called NAME
    file(GLOB_RECURSE KERNEL_SOURCES CONFIGURE_DEPENDS ${PROJECT_SOURCE_DIR}/lofi/shared/*.hpp
        ${PROJECT_SOURCE_DIR}/lofi/cuda/*.hpp ${PROJECT_SOURCE_DIR}/lofi/cuda/*.cu)
    set(KERNEL_TARGET -arch=${LOFI_GPU})
    function(add_kernels NAME SOURCE OUTPUT)
        add_custom_command(OUTPUT ${OUTPUT}
            COMMAND ${CUDAToolkit_NVCC_EXECUTABLE} -std=c++23 ${KERNEL_TARGET} -ccbin ${CMAKE_CXX_COMPILER}
                --expt-relaxed-constexpr -Werror all-warnings -I${PROJECT_SOURCE_DIR}
                -fatbin ${SOURCE} -o ${OUTPUT}
            DEPENDS ${SOURCE} ${KERNEL_SOURCES} ${ARGN}
            VERBATIM
        )
        add_custom_target(${NAME} DEPENDS ${OUTPUT})
    endfunction()

    # lofi/cuda.hpp has the same list. These are two files, so that make can compile them at the same time.
    add_library(lofi_cuda INTERFACE)
    add_library(lofi::cuda ALIAS lofi_cuda)
    foreach(KERNELS kernels matmul)
        add_kernels(lofi_${KERNELS} ${PROJECT_SOURCE_DIR}/lofi/cuda/${KERNELS}.cu
            ${PROJECT_BINARY_DIR}/${KERNELS}.fatbin)
        add_dependencies(lofi_cuda lofi_${KERNELS})
    endforeach()
    if(GPU_VERSION MATCHES "^(9\\.0|sm_90a?)")
        set(KERNEL_TARGET -gencode arch=compute_90a,code=sm_90a)
        add_kernels(lofi_matmul_hopper ${PROJECT_SOURCE_DIR}/lofi/cuda/matmul_hopper.cu
            ${PROJECT_BINARY_DIR}/matmul_hopper.fatbin)
        set(KERNEL_TARGET -arch=${LOFI_GPU}) # For all other kernels
        add_dependencies(lofi_cuda lofi_matmul_hopper)
        target_compile_definitions(lofi_cuda INTERFACE LOFI_HOPPER_KERNELS)
    endif()
    target_compile_definitions(lofi_cuda INTERFACE LOFI_KERNELS="${PROJECT_BINARY_DIR}")
    target_link_libraries(lofi_cuda INTERFACE lofi_ai CUDA::cublas CUDA::cudart)

    # Only conv2d() needs cuDNN. The one of PyTorch has no libcudnn.so, which is only a link to the other name.
    find_path(CUDNN_INCLUDE_DIR cudnn.h HINTS ENV CUDNN_ROOT PATH_SUFFIXES include)
    find_library(CUDNN_LIBRARY NAMES cudnn libcudnn.so.9 HINTS ENV CUDNN_ROOT PATH_SUFFIXES lib)
    if(CUDNN_INCLUDE_DIR AND CUDNN_LIBRARY)
        set(LOFI_HAS_CUDNN TRUE)
        target_include_directories(lofi_cuda SYSTEM INTERFACE ${CUDNN_INCLUDE_DIR})
        target_link_libraries(lofi_cuda INTERFACE ${CUDNN_LIBRARY})
        target_compile_definitions(lofi_cuda INTERFACE LOFI_CUDNN)
    else()
        message(STATUS "Building without convolution on the GPU, because there is no cuDNN. CUDNN_ROOT can say where it is")
    endif()
else()
    message(STATUS "Building without the GPU, because there is no nvcc 13.3 or newer, or no cuBLAS")
endif()

# A project that uses this library doesn't need the rest
if(PROJECT_IS_TOP_LEVEL)
    enable_testing()
    add_compile_definitions(PROJECT_SOURCE_DIR="${PROJECT_SOURCE_DIR}")

    add_subdirectory(benchmark)
    add_subdirectory(examples)
    add_subdirectory(test)
endif()
