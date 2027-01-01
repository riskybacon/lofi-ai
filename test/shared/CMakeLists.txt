# Checks that lofi/shared can be used in CUDA kernels

# This compiles all of its headers without exceptions, because kernels can't throw. The compiler of
# CUDA doesn't always report a `throw` in a constexpr function, and leaves it out. The only include
# directory is a link to lofi/shared, so it also can't include anything else of this library.
file(GLOB_RECURSE SHARED_HEADERS CONFIGURE_DEPENDS RELATIVE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/lofi/shared/*.hpp)
list(TRANSFORM SHARED_HEADERS REPLACE "(.+)" "#include <\\1>\n")
list(JOIN SHARED_HEADERS "" SHARED_INCLUDES)
file(GENERATE OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/all_headers.cpp CONTENT "${SHARED_INCLUDES}")
file(MAKE_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/include/lofi)
file(CREATE_LINK ${PROJECT_SOURCE_DIR}/lofi/shared ${CMAKE_CURRENT_BINARY_DIR}/include/lofi/shared SYMBOLIC)

add_library(shared_without_exceptions OBJECT ${CMAKE_CURRENT_BINARY_DIR}/all_headers.cpp)
target_include_directories(shared_without_exceptions PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/include)
target_compile_options(shared_without_exceptions PRIVATE -fno-exceptions)

# These compile kernels, but don't run them, so they need nvcc but no GPU
find_program(NVCC nvcc)
set(COMPILE_KERNELS ${NVCC} -x cu -std=c++23 -ccbin ${CMAKE_CXX_COMPILER} --expt-relaxed-constexpr
    -Werror all-warnings -I${CMAKE_CURRENT_BINARY_DIR}/include -ptx)
add_test(NAME compile_kernels
    COMMAND ${COMPILE_KERNELS} ${CMAKE_CURRENT_SOURCE_DIR}/kernels.cpp -o ${CMAKE_CURRENT_BINARY_DIR}/kernels.ptx
)
add_test_target(compile_kernels)
add_test(NAME compare_overhead
    COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/compare_overhead.py
        ${COMPILE_KERNELS} ${CMAKE_CURRENT_SOURCE_DIR}/overhead.cpp -o -
)
add_test_target(compare_overhead)
if(NVCC)
    execute_process(COMMAND ${NVCC} --version OUTPUT_VARIABLE NVCC_VERSION)
    string(REGEX MATCH "release ([0-9.]+)" NVCC_VERSION "${NVCC_VERSION}")
    set(NVCC_VERSION ${CMAKE_MATCH_1})
endif()
if(NOT NVCC OR NVCC_VERSION VERSION_LESS 13.3 OR NOT CMAKE_CXX_COMPILER_ID STREQUAL "GNU"
    OR CMAKE_CXX_COMPILER_VERSION VERSION_LESS 14)
    set_tests_properties(compile_kernels compare_overhead PROPERTIES DISABLED TRUE)
endif()
