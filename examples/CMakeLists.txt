add_executable(mlp_bn mlp_bn.cpp)
target_include_directories(mlp_bn PRIVATE ${INCLUDE_DIRS})
target_link_libraries(mlp_bn PRIVATE ${OpenBLAS_LIBRARIES})

add_executable(mlp mlp.cpp)
target_include_directories(mlp PRIVATE ${INCLUDE_DIRS})
target_link_libraries(mlp PRIVATE ${OpenBLAS_LIBRARIES})

add_executable(gpt gpt.cpp)
target_include_directories(gpt PRIVATE ${INCLUDE_DIRS})
target_link_libraries(gpt PRIVATE ${OpenBLAS_LIBRARIES})

add_executable(names_gpt names_gpt.cpp)
target_include_directories(names_gpt PRIVATE ${INCLUDE_DIRS})
target_link_libraries(names_gpt PRIVATE ${OpenBLAS_LIBRARIES})

add_executable(qwen qwen.cpp)
target_include_directories(qwen PRIVATE ${INCLUDE_DIRS})
target_link_libraries(qwen PRIVATE ${OpenBLAS_LIBRARIES})

add_executable(one_layer one_layer.cpp)
target_include_directories(one_layer PRIVATE ${INCLUDE_DIRS})
target_link_libraries(one_layer PRIVATE ${OpenBLAS_LIBRARIES})

# The same programs on the GPU, and with matrix products in BF16
if(TARGET lofi_cuda)
    foreach(EXAMPLE gpt names_gpt qwen)
        foreach(SUFFIX on_gpu on_gpu_bf16)
            set(PROGRAM ${EXAMPLE}_${SUFFIX})
            add_executable(${PROGRAM} ${EXAMPLE}.cpp)
            target_include_directories(${PROGRAM} PRIVATE ${INCLUDE_DIRS})
            target_link_libraries(${PROGRAM} PRIVATE ${OpenBLAS_LIBRARIES} lofi_cuda)
            target_compile_definitions(${PROGRAM} PRIVATE RUN_ON_GPU)
        endforeach()
        target_compile_definitions(${EXAMPLE}_on_gpu_bf16 PRIVATE BF16_PRODUCTS)
    endforeach()
endif()
