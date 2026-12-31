add_executable(training_step training_step.cpp)
target_link_libraries(training_step PRIVATE lofi::ai)

add_executable(tiled_matmul tiled_matmul.cpp)
target_link_libraries(tiled_matmul PRIVATE lofi::ai)

add_executable(row_operations row_operations.cpp)
target_link_libraries(row_operations PRIVATE lofi::ai)

if(TARGET lofi::cuda)
    add_executable(tensor_cores tensor_cores.cpp)
    target_link_libraries(tensor_cores PRIVATE lofi::cuda)

    foreach(BENCHMARK qwen_tokens qwen_requests)
        add_executable(${BENCHMARK} ${BENCHMARK}.cpp)
        target_link_libraries(${BENCHMARK} PRIVATE lofi::cuda)
        target_compile_definitions(${BENCHMARK} PRIVATE RUN_ON_GPU)
    endforeach()

    set(TILE_KERNELS ${CMAKE_CURRENT_BINARY_DIR}/matmul_tiles.fatbin)
    add_kernels(tile_kernels ${CMAKE_CURRENT_SOURCE_DIR}/matmul_tiles.cu ${TILE_KERNELS}
        ${CMAKE_CURRENT_SOURCE_DIR}/matmul_tiles.hpp)
    add_executable(matmul_tiles matmul_tiles.cpp)
    add_dependencies(matmul_tiles tile_kernels)
    target_compile_definitions(matmul_tiles PRIVATE TILE_KERNELS="${TILE_KERNELS}")
    target_link_libraries(matmul_tiles PRIVATE lofi::cuda)
endif()
