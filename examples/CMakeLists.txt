add_executable(mlp_bn mlp_bn.cpp)
target_link_libraries(mlp_bn PRIVATE lofi::ai)

add_executable(mlp mlp.cpp)
target_link_libraries(mlp PRIVATE lofi::ai)

add_executable(gpt gpt.cpp)
target_link_libraries(gpt PRIVATE lofi::ai)

add_executable(names_gpt names_gpt.cpp)
target_link_libraries(names_gpt PRIVATE lofi::ai)

add_executable(one_layer one_layer.cpp)
target_link_libraries(one_layer PRIVATE lofi::ai)

add_executable(digits digits.cpp)
target_link_libraries(digits PRIVATE lofi::ai)

# The same programs on the GPU, and with matrix products in BF16
if(TARGET lofi::cuda)
    foreach(EXAMPLE gpt names_gpt)
        foreach(SUFFIX on_gpu on_gpu_bf16)
            set(PROGRAM ${EXAMPLE}_${SUFFIX})
            add_executable(${PROGRAM} ${EXAMPLE}.cpp)
            target_link_libraries(${PROGRAM} PRIVATE lofi::cuda)
            target_compile_definitions(${PROGRAM} PRIVATE RUN_ON_GPU)
        endforeach()
        target_compile_definitions(${EXAMPLE}_on_gpu_bf16 PRIVATE BF16_PRODUCTS)
    endforeach()
endif()
if(LOFI_HAS_CUDNN)
    add_executable(digits_on_gpu digits.cpp)
    target_link_libraries(digits_on_gpu PRIVATE lofi::cuda)
    target_compile_definitions(digits_on_gpu PRIVATE RUN_ON_GPU)
endif()
