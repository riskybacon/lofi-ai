# Compares Qwen3 with the version of Hugging Face, see AGENTS.md. The tests are skipped without the files for it.
set(QWEN_ORACLE "" CACHE PATH "A folder with Qwen3 and with what the version of Hugging Face computes")

add_executable(compare_qwen compare_qwen.cpp)
target_include_directories(compare_qwen PRIVATE ${INCLUDE_DIRS})
target_link_libraries(compare_qwen PRIVATE ${OpenBLAS_LIBRARIES})
add_test(NAME compare_qwen COMMAND compare_qwen "${QWEN_ORACLE}")

add_executable(compare_tokenizer compare_tokenizer.cpp)
target_include_directories(compare_tokenizer PRIVATE ${INCLUDE_DIRS})
target_link_libraries(compare_tokenizer PRIVATE ${OpenBLAS_LIBRARIES})
add_test(NAME compare_tokenizer COMMAND compare_tokenizer "${QWEN_ORACLE}")

if(TARGET lofi_cuda)
    add_executable(compare_qwen_on_gpu compare_qwen.cpp)
    target_include_directories(compare_qwen_on_gpu PRIVATE ${INCLUDE_DIRS})
    target_link_libraries(compare_qwen_on_gpu PRIVATE ${OpenBLAS_LIBRARIES} lofi_cuda)
    target_compile_definitions(compare_qwen_on_gpu PRIVATE RUN_ON_GPU)
    add_test(NAME compare_qwen_on_gpu COMMAND compare_qwen_on_gpu "${QWEN_ORACLE}")
    set_tests_properties(compare_qwen_on_gpu PROPERTIES SKIP_RETURN_CODE 77 LABELS qwen)
endif()
set_tests_properties(compare_qwen compare_tokenizer PROPERTIES SKIP_RETURN_CODE 77 LABELS qwen)
