add_executable(training_step training_step.cpp)
target_include_directories(training_step PRIVATE ${INCLUDE_DIRS})
target_link_libraries(training_step PRIVATE ${OpenBLAS_LIBRARIES})
