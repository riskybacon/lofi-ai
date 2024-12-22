# add_executable(test_storage test_storage.cpp)
# target_include_directories(test_storage PRIVATE ${INCLUDE_DIRS})
# target_link_libraries(test_storage PRIVATE ${OpenBLAS_LIBRARIES})

# add_executable(test_context test_context.cpp)
# target_include_directories(test_context PRIVATE ${INCLUDE_DIRS})
# target_link_libraries(test_context PRIVATE ${OpenBLAS_LIBRARIES})

# add_executable(test_engine test_engine.cpp)
# target_include_directories(test_engine PRIVATE ${INCLUDE_DIRS})
# target_link_libraries(test_engine PRIVATE ${OpenBLAS_LIBRARIES})

add_executable(test_layout test_layout.cpp)
target_include_directories(test_layout PRIVATE ${INCLUDE_DIRS})
target_link_libraries(test_layout PRIVATE ${OpenBLAS_LIBRARIES})

if(CMAKE_CUDA_COMPILER)
    set_source_files_properties(test_layout.cpp PROPERTIES LANGUAGE CUDA)
    set_target_properties(test_layout PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
    set_target_properties(test_layout PROPERTIES CUDA_ARCHITECTURES "80")
endif()

add_executable(test_tensor test_tensor.cpp)
target_include_directories(test_tensor PRIVATE ${INCLUDE_DIRS})
target_link_libraries(test_tensor PRIVATE ${OpenBLAS_LIBRARIES})

if(CMAKE_CUDA_COMPILER)
    set_source_files_properties(test_tensor.cpp PROPERTIES LANGUAGE CUDA)
    set_target_properties(test_tensor PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
    set_target_properties(test_tensor PROPERTIES CUDA_ARCHITECTURES "80")
endif()

# add_executable(test_layout_cuda test_layout.cu)
# set_target_properties(test_layout_cuda PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
# set_target_properties(test_layout_cuda PROPERTIES CUDA_ARCHITECTURES "80") # Specify CUDA architectures
# target_include_directories(test_layout_cuda PRIVATE ${INCLUDE_DIRS})
# target_link_libraries(test_layout_cuda PRIVATE ${OpenBLAS_LIBRARIES} ${CUDA_LIBRARIES})

# add_executable(test_tensor_cuda test_tensor.cu)
# set_target_properties(test_tensor_cuda PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
# set_target_properties(test_tensor_cuda PROPERTIES CUDA_ARCHITECTURES "80") # Specify CUDA architectures
# target_include_directories(test_tensor_cuda PRIVATE ${INCLUDE_DIRS})
# target_link_libraries(test_tensor_cuda PRIVATE ${OpenBLAS_LIBRARIES} ${CUDA_LIBRARIES})

add_subdirectory(pytorch)
