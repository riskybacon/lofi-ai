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

add_executable(test_vector test_vector.cpp)
target_include_directories(test_vector PRIVATE ${INCLUDE_DIRS})
target_link_libraries(test_vector PRIVATE ${OpenBLAS_LIBRARIES})

if(CMAKE_CUDA_COMPILER)
    set_source_files_properties(test_vector.cpp PROPERTIES LANGUAGE CUDA)
    set_target_properties(test_vector PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
    set_target_properties(test_vector PROPERTIES CUDA_ARCHITECTURES "80")
endif()

add_executable(test_cpu_ops test_cpu_ops.cpp)
target_include_directories(test_cpu_ops PRIVATE ${INCLUDE_DIRS})
target_link_libraries(test_cpu_ops PRIVATE ${OpenBLAS_LIBRARIES})

add_subdirectory(pytorch)
