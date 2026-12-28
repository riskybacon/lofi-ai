add_executable(training_step training_step.cpp)
target_include_directories(training_step PRIVATE ${INCLUDE_DIRS})
target_link_libraries(training_step PRIVATE ${OpenBLAS_LIBRARIES})

add_executable(tiled_matmul tiled_matmul.cpp)
target_include_directories(tiled_matmul PRIVATE ${INCLUDE_DIRS})
target_link_libraries(tiled_matmul PRIVATE ${OpenBLAS_LIBRARIES})

add_executable(row_operations row_operations.cpp)
target_include_directories(row_operations PRIVATE ${INCLUDE_DIRS})
target_link_libraries(row_operations PRIVATE ${OpenBLAS_LIBRARIES})
