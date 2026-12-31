# Checks that all code is formatted. To format it, run `clang-format -i` on the files that this lists.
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
if(NOT CLANG_FORMAT)
    set_tests_properties(format PROPERTIES DISABLED TRUE)
endif()

add_executable(test_layout test_layout.cpp)
target_link_libraries(test_layout PRIVATE lofi::ai)
add_test(NAME test_layout COMMAND test_layout)

add_executable(test_tiles test_tiles.cpp)
target_link_libraries(test_tiles PRIVATE lofi::ai)
add_test(NAME test_tiles COMMAND test_tiles)

add_executable(test_tensor test_tensor.cpp other_file.cpp)
target_link_libraries(test_tensor PRIVATE lofi::ai)
add_test(NAME test_tensor COMMAND test_tensor)

add_executable(test_tensor_gradients test_tensor_gradients.cpp)
target_link_libraries(test_tensor_gradients PRIVATE lofi::ai)
add_test(NAME test_tensor_gradients COMMAND test_tensor_gradients)

add_executable(test_nn test_nn.cpp)
target_link_libraries(test_nn PRIVATE lofi::ai)
add_test(NAME test_nn COMMAND test_nn)

add_executable(test_optim test_optim.cpp)
target_link_libraries(test_optim PRIVATE lofi::ai)
add_test(NAME test_optim COMMAND test_optim)

add_executable(test_gpt test_gpt.cpp)
target_link_libraries(test_gpt PRIVATE lofi::ai)
add_test(NAME test_gpt COMMAND test_gpt)

add_executable(test_safetensors test_safetensors.cpp)
target_link_libraries(test_safetensors PRIVATE lofi::ai)
add_test(NAME test_safetensors COMMAND test_safetensors)

if(TARGET lofi::cuda)
    add_executable(test_cuda test_cuda.cpp)
    target_link_libraries(test_cuda PRIVATE lofi::cuda)
    add_test(NAME test_cuda COMMAND test_cuda)
    set_tests_properties(test_cuda PROPERTIES SKIP_RETURN_CODE 77) # There is no GPU
endif()

# Another project that uses this library, without the GPU, so that it doesn't compile the kernels again
add_test(NAME use_as_dependency
    COMMAND ${CMAKE_CTEST_COMMAND} --build-and-test ${CMAKE_CURRENT_SOURCE_DIR}/dependency
        ${CMAKE_CURRENT_BINARY_DIR}/dependency --build-generator ${CMAKE_GENERATOR} --build-options
        -DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER} -DOpenBLAS_DIR=${OpenBLAS_DIR}
        -DCMAKE_DISABLE_FIND_PACKAGE_CUDAToolkit=ON --test-command program
)

add_subdirectory(pytorch)
add_subdirectory(qwen)
add_subdirectory(shared)
