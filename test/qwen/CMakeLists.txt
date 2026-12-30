# Compares Qwen3 and Qwen3.5 with the version of Hugging Face, see AGENTS.md. The tests are skipped without the files.
set(QWEN_ORACLE "" CACHE PATH "A folder with Qwen3 and with what the version of Hugging Face computes")
set(QWEN35_ORACLE "" CACHE PATH "The same for Qwen3.5")

add_executable(compare_qwen compare_qwen.cpp)
target_include_directories(compare_qwen PRIVATE ${INCLUDE_DIRS})
target_link_libraries(compare_qwen PRIVATE ${OpenBLAS_LIBRARIES})
add_test(NAME compare_qwen COMMAND compare_qwen "${QWEN_ORACLE}")
# Several tests, which can run at the same time, because the CPU is slow
add_test(NAME compare_qwen35 COMMAND compare_qwen "${QWEN35_ORACLE}" one capital chinese)
add_test(NAME compare_qwen35_code COMMAND compare_qwen "${QWEN35_ORACLE}" code)
add_test(NAME compare_qwen35_story COMMAND compare_qwen "${QWEN35_ORACLE}" story)

add_executable(compare_tokenizer compare_tokenizer.cpp)
target_include_directories(compare_tokenizer PRIVATE ${INCLUDE_DIRS})
target_link_libraries(compare_tokenizer PRIVATE ${OpenBLAS_LIBRARIES})
add_test(NAME compare_tokenizer COMMAND compare_tokenizer "${QWEN_ORACLE}")
add_test(NAME compare_tokenizer35 COMMAND compare_tokenizer "${QWEN35_ORACLE}")

if(TARGET lofi_cuda)
    add_executable(compare_qwen_on_gpu compare_qwen.cpp)
    target_include_directories(compare_qwen_on_gpu PRIVATE ${INCLUDE_DIRS})
    target_link_libraries(compare_qwen_on_gpu PRIVATE ${OpenBLAS_LIBRARIES} lofi_cuda)
    target_compile_definitions(compare_qwen_on_gpu PRIVATE RUN_ON_GPU)
    add_test(NAME compare_qwen_on_gpu COMMAND compare_qwen_on_gpu "${QWEN_ORACLE}")
    add_test(NAME compare_qwen35_on_gpu COMMAND compare_qwen_on_gpu "${QWEN35_ORACLE}")
    set_tests_properties(compare_qwen_on_gpu compare_qwen35_on_gpu PROPERTIES SKIP_RETURN_CODE 77 LABELS qwen)
endif()
set_tests_properties(compare_qwen compare_qwen35 compare_qwen35_code compare_qwen35_story compare_tokenizer
    compare_tokenizer35 PROPERTIES SKIP_RETURN_CODE 77 LABELS qwen)
