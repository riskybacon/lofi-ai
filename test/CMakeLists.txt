# Checks that all code is formatted. To format it, run `clang-format -i` on the files that this lists.
find_program(CLANG_FORMAT clang-format)
file(GLOB_RECURSE FORMATTED_FILES CONFIGURE_DEPENDS
    ${PROJECT_SOURCE_DIR}/lofi/*.hpp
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

add_executable(test_storage test_storage.cpp)
target_include_directories(test_storage PRIVATE ${INCLUDE_DIRS})
target_link_libraries(test_storage PRIVATE ${OpenBLAS_LIBRARIES})
add_test(NAME test_storage COMMAND test_storage)

add_executable(test_context test_context.cpp)
target_include_directories(test_context PRIVATE ${INCLUDE_DIRS})
target_link_libraries(test_context PRIVATE ${OpenBLAS_LIBRARIES})
add_test(NAME test_context COMMAND test_context)

add_executable(test_engine test_engine.cpp)
target_include_directories(test_engine PRIVATE ${INCLUDE_DIRS})
target_link_libraries(test_engine PRIVATE ${OpenBLAS_LIBRARIES})
add_test(NAME test_engine COMMAND test_engine)

add_executable(test_layout test_layout.cpp)
target_include_directories(test_layout PRIVATE ${INCLUDE_DIRS})
target_link_libraries(test_layout PRIVATE ${OpenBLAS_LIBRARIES})
add_test(NAME test_layout COMMAND test_layout)

add_executable(test_tiles test_tiles.cpp)
target_include_directories(test_tiles PRIVATE ${INCLUDE_DIRS})
target_link_libraries(test_tiles PRIVATE ${OpenBLAS_LIBRARIES})
add_test(NAME test_tiles COMMAND test_tiles)

add_executable(test_tensor test_tensor.cpp other_file.cpp)
target_include_directories(test_tensor PRIVATE ${INCLUDE_DIRS})
target_link_libraries(test_tensor PRIVATE ${OpenBLAS_LIBRARIES})
add_test(NAME test_tensor COMMAND test_tensor)

add_executable(test_gradients test_gradients.cpp)
target_include_directories(test_gradients PRIVATE ${INCLUDE_DIRS})
target_link_libraries(test_gradients PRIVATE ${OpenBLAS_LIBRARIES})
add_test(NAME test_gradients COMMAND test_gradients)

add_executable(test_tensor_gradients test_tensor_gradients.cpp)
target_include_directories(test_tensor_gradients PRIVATE ${INCLUDE_DIRS})
target_link_libraries(test_tensor_gradients PRIVATE ${OpenBLAS_LIBRARIES})
add_test(NAME test_tensor_gradients COMMAND test_tensor_gradients)

add_executable(test_optim test_optim.cpp)
target_include_directories(test_optim PRIVATE ${INCLUDE_DIRS})
target_link_libraries(test_optim PRIVATE ${OpenBLAS_LIBRARIES})
add_test(NAME test_optim COMMAND test_optim)

add_executable(test_gpt test_gpt.cpp)
target_include_directories(test_gpt PRIVATE ${INCLUDE_DIRS})
target_link_libraries(test_gpt PRIVATE ${OpenBLAS_LIBRARIES})
add_test(NAME test_gpt COMMAND test_gpt)

add_subdirectory(pytorch)
add_subdirectory(shared)
