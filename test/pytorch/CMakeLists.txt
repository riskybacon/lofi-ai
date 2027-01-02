add_executable(test_pytorch_equivalence EXCLUDE_FROM_ALL test_pytorch_equivalence.cpp)
target_include_directories(test_pytorch_equivalence PRIVATE ${CMAKE_BINARY_DIR}/test/pytorch)
target_link_libraries(test_pytorch_equivalence PRIVATE lofi::ai)

add_test(NAME make_pytorch_fixtures
    COMMAND ${CMAKE_COMMAND} -E env python3 ${CMAKE_SOURCE_DIR}/test/pytorch/make_tensors.py ${CMAKE_SOURCE_DIR}/examples/names.txt ${CMAKE_BINARY_DIR}/test/pytorch/data
)

set_tests_properties(make_pytorch_fixtures PROPERTIES FIXTURES_SETUP pytorch_fixtures)

add_test(NAME build_test_pytorch_equivalence
    COMMAND ${CMAKE_COMMAND} --build ${CMAKE_BINARY_DIR} --target test_pytorch_equivalence
)

set_tests_properties(build_test_pytorch_equivalence
    PROPERTIES FIXTURES_SETUP test_pytorch_equivalence_executable FIXTURES_REQUIRED pytorch_fixtures)

add_test(NAME test_pytorch_equivalence
    COMMAND test_pytorch_equivalence ${CMAKE_BINARY_DIR}/test/pytorch/data
)
set_tests_properties(test_pytorch_equivalence PROPERTIES FIXTURES_REQUIRED test_pytorch_equivalence_executable)

add_executable(test_pytorch_equivalence_bn EXCLUDE_FROM_ALL test_pytorch_equivalence_bn.cpp)
target_include_directories(test_pytorch_equivalence_bn PRIVATE ${CMAKE_BINARY_DIR}/test/pytorch)
target_link_libraries(test_pytorch_equivalence_bn PRIVATE lofi::ai)

add_test(NAME make_pytorch_fixtures_bn
    COMMAND ${CMAKE_COMMAND} -E env python3 ${CMAKE_SOURCE_DIR}/test/pytorch/make_tensors_bn.py ${CMAKE_SOURCE_DIR}/examples/names.txt ${CMAKE_BINARY_DIR}/test/pytorch/data_bn
)

set_tests_properties(make_pytorch_fixtures_bn PROPERTIES FIXTURES_SETUP pytorch_fixtures)

add_test(NAME build_test_pytorch_equivalence_bn
    COMMAND ${CMAKE_COMMAND} --build ${CMAKE_BINARY_DIR} --target test_pytorch_equivalence_bn
)

set_tests_properties(build_test_pytorch_equivalence_bn
    PROPERTIES FIXTURES_SETUP test_pytorch_equivalence_bn_executable FIXTURES_REQUIRED pytorch_fixtures)

add_test(NAME test_pytorch_equivalence_bn
    COMMAND test_pytorch_equivalence_bn ${CMAKE_BINARY_DIR}/test/pytorch/data
)
set_tests_properties(test_pytorch_equivalence_bn PROPERTIES FIXTURES_REQUIRED test_pytorch_equivalence_bn_executable)

# Compares Tensor with PyTorch on random programs
add_executable(run_programs run_programs.cpp)
target_link_libraries(run_programs PRIVATE lofi::ai)
add_test(NAME compare_random_programs
    COMMAND ${CMAKE_COMMAND} -E env python3 ${CMAKE_CURRENT_SOURCE_DIR}/compare_random_programs.py $<TARGET_FILE:run_programs>
)
add_test_target(compare_random_programs run_programs)

# The same on the GPU, with the operations that have kernels
if(TARGET lofi::cuda)
    add_executable(run_programs_on_gpu run_programs.cpp)
    target_link_libraries(run_programs_on_gpu PRIVATE lofi::cuda)
    target_compile_definitions(run_programs_on_gpu PRIVATE RUN_ON_GPU)
    add_test(NAME compare_random_programs_on_gpu
        COMMAND ${CMAKE_COMMAND} -E env python3 ${CMAKE_CURRENT_SOURCE_DIR}/compare_random_programs.py $<TARGET_FILE:run_programs_on_gpu> --gpu
    )
    add_test_target(compare_random_programs_on_gpu run_programs_on_gpu)

    add_executable(train_gpt_on_gpu train_gpt.cpp)
    target_link_libraries(train_gpt_on_gpu PRIVATE lofi::cuda)
    target_compile_definitions(train_gpt_on_gpu PRIVATE RUN_ON_GPU)
    add_test(NAME compare_training_on_gpu
        COMMAND ${CMAKE_COMMAND} -E env python3 ${CMAKE_CURRENT_SOURCE_DIR}/compare_training.py $<TARGET_FILE:train_gpt_on_gpu> ${CMAKE_SOURCE_DIR}/examples/names.txt
    )
    add_test_target(compare_training_on_gpu train_gpt_on_gpu)
    set_tests_properties(compare_random_programs_on_gpu compare_training_on_gpu PROPERTIES SKIP_RETURN_CODE 77 LABELS pytorch)
endif()

# Compares the training of a GPT with PyTorch
add_executable(train_gpt train_gpt.cpp)
target_link_libraries(train_gpt PRIVATE lofi::ai)
add_test(NAME compare_training
    COMMAND ${CMAKE_COMMAND} -E env python3 ${CMAKE_CURRENT_SOURCE_DIR}/compare_training.py $<TARGET_FILE:train_gpt> ${CMAKE_SOURCE_DIR}/examples/names.txt
)
add_test_target(compare_training train_gpt)

# The same for the model that recognizes digits
add_executable(train_digits train_digits.cpp)
target_link_libraries(train_digits PRIVATE lofi::ai)
add_test(NAME compare_digits
    COMMAND ${CMAKE_COMMAND} -E env python3 ${CMAKE_CURRENT_SOURCE_DIR}/compare_digits.py $<TARGET_FILE:train_digits>
)
add_test_target(compare_digits train_digits)

if(LOFI_HAS_CUDNN)
    add_executable(train_digits_on_gpu train_digits.cpp)
    target_link_libraries(train_digits_on_gpu PRIVATE lofi::cuda)
    target_compile_definitions(train_digits_on_gpu PRIVATE RUN_ON_GPU)
    add_test(NAME compare_digits_on_gpu
        COMMAND ${CMAKE_COMMAND} -E env python3 ${CMAKE_CURRENT_SOURCE_DIR}/compare_digits.py $<TARGET_FILE:train_digits_on_gpu>
    )
    add_test_target(compare_digits_on_gpu train_digits_on_gpu)
    set_tests_properties(compare_digits_on_gpu PROPERTIES SKIP_RETURN_CODE 77 LABELS pytorch)
endif()

# These need PyTorch. Skip them with `ctest -LE pytorch`.
set_tests_properties(
    compare_random_programs
    compare_training
    compare_digits
    make_pytorch_fixtures
    build_test_pytorch_equivalence
    test_pytorch_equivalence
    make_pytorch_fixtures_bn
    build_test_pytorch_equivalence_bn
    test_pytorch_equivalence_bn
    PROPERTIES LABELS pytorch
)
