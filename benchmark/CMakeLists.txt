add_executable(training_step training_step.cpp)
target_include_directories(training_step PRIVATE ${INCLUDE_DIRS})
target_link_libraries(training_step PRIVATE ${OpenBLAS_LIBRARIES})

add_executable(tiled_matmul tiled_matmul.cpp)
target_include_directories(tiled_matmul PRIVATE ${INCLUDE_DIRS})
target_link_libraries(tiled_matmul PRIVATE ${OpenBLAS_LIBRARIES})

add_executable(row_operations row_operations.cpp)
target_include_directories(row_operations PRIVATE ${INCLUDE_DIRS})
target_link_libraries(row_operations PRIVATE ${OpenBLAS_LIBRARIES})

if(TARGET lofi_cuda)
    add_executable(tensor_cores tensor_cores.cpp)
    target_include_directories(tensor_cores PRIVATE ${INCLUDE_DIRS})
    target_link_libraries(tensor_cores PRIVATE ${OpenBLAS_LIBRARIES} lofi_cuda)

    foreach(BENCHMARK qwen_tokens qwen_requests)
        add_executable(${BENCHMARK} ${BENCHMARK}.cpp)
        target_include_directories(${BENCHMARK} PRIVATE ${INCLUDE_DIRS})
        target_link_libraries(${BENCHMARK} PRIVATE ${OpenBLAS_LIBRARIES} lofi_cuda)
        target_compile_definitions(${BENCHMARK} PRIVATE RUN_ON_GPU)
    endforeach()

    set(TILE_KERNELS ${CMAKE_CURRENT_BINARY_DIR}/matmul_tiles.fatbin)
    add_kernels(tile_kernels ${CMAKE_CURRENT_SOURCE_DIR}/matmul_tiles.cu ${TILE_KERNELS}
        ${CMAKE_CURRENT_SOURCE_DIR}/matmul_tiles.hpp)
    add_executable(matmul_tiles matmul_tiles.cpp)
    add_dependencies(matmul_tiles tile_kernels)
    target_compile_definitions(matmul_tiles PRIVATE TILE_KERNELS="${TILE_KERNELS}")
    target_include_directories(matmul_tiles PRIVATE ${INCLUDE_DIRS})
    target_link_libraries(matmul_tiles PRIVATE ${OpenBLAS_LIBRARIES} lofi_cuda)
endif()
