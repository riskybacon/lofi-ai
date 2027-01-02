# Checks that all code is formatted. `pixi run format` formats it.
find_program(CLANG_FORMAT clang-format)
file(GLOB_RECURSE FORMATTED_FILES CONFIGURE_DEPENDS
    ${PROJECT_SOURCE_DIR}/lofi/*.hpp
    ${PROJECT_SOURCE_DIR}/lofi/*.cu
    ${PROJECT_SOURCE_DIR}/benchmark/*.cpp
    ${PROJECT_SOURCE_DIR}/examples/*.cpp
    ${PROJECT_SOURCE_DIR}/examples/*.hpp
    ${PROJECT_SOURCE_DIR}/test/*.cpp
    ${PROJECT_SOURCE_DIR}/test/*.hpp
)
add_test(NAME format COMMAND ${CLANG_FORMAT} --dry-run -Werror ${FORMATTED_FILES})
set_tests_properties(format PROPERTIES LABELS quick)
if(NOT CLANG_FORMAT)
    set_tests_properties(format PROPERTIES DISABLED TRUE)
endif()

# These only take a few seconds. The target `quick_tests` builds them, and `ctest -L quick` runs them. With -O1, they
# and the tests on the GPU compile in half the time. The comparisons with PyTorch use -O3, like other programs.
add_custom_target(quick_tests)
function(add_quick_test NAME)
    add_executable(${NAME} ${NAME}.cpp ${ARGN})
    target_link_libraries(${NAME} PRIVATE lofi::ai)
    target_compile_options(${NAME} PRIVATE $<$<CONFIG:Release>:-O1>)
    add_test(NAME ${NAME} COMMAND ${NAME})
    set_tests_properties(${NAME} PROPERTIES LABELS quick)
    add_dependencies(quick_tests ${NAME})
endfunction()

add_quick_test(test_layout)
add_quick_test(test_tiles)
add_quick_test(test_tensor other_file.cpp)
add_quick_test(test_tensor_gradients)
add_quick_test(test_nn)
add_quick_test(test_optim)
add_quick_test(test_gpt)
add_quick_test(test_safetensors)
add_quick_test(test_digits)

if(TARGET lofi::cuda)
    foreach(NAME test_cuda test_cuda_fused)
        add_executable(${NAME} ${NAME}.cpp)
        target_link_libraries(${NAME} PRIVATE lofi::cuda)
        target_compile_options(${NAME} PRIVATE $<$<CONFIG:Release>:-O1>)
        add_test(NAME ${NAME} COMMAND ${NAME})
        set_tests_properties(${NAME} PROPERTIES SKIP_RETURN_CODE 77) # There is no GPU
    endforeach()
endif()

# `pixi run test-one NAME` builds the target NAME. For a test that isn't a program itself, this adds one that builds
# what the test needs.
function(add_test_target NAME)
    add_custom_target(${NAME})
    if(ARGN)
        add_dependencies(${NAME} ${ARGN})
    endif()
endfunction()

# Another project that uses this library, without the GPU, so that it doesn't compile the kernels again
add_test(NAME use_as_dependency
    COMMAND ${CMAKE_CTEST_COMMAND} --build-and-test ${CMAKE_CURRENT_SOURCE_DIR}/dependency
        ${CMAKE_CURRENT_BINARY_DIR}/dependency --build-generator ${CMAKE_GENERATOR} --build-options
        -DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER} -DOpenBLAS_DIR=${OpenBLAS_DIR}
        -DCMAKE_DISABLE_FIND_PACKAGE_CUDAToolkit=ON --test-command program
)
add_test_target(use_as_dependency)

add_subdirectory(pytorch)
add_subdirectory(shared)
