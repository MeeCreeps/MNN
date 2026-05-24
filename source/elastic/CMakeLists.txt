# Elastic weight management (phase 1, static budget) — pure logic + backend
# wrappers. Gated by MNN_ELASTIC at the parent CMakeLists; this file is only
# included when the option is ON.

file(GLOB MNN_Elastic_SRC
    ${CMAKE_CURRENT_LIST_DIR}/*.hpp
    ${CMAKE_CURRENT_LIST_DIR}/*.cpp)

add_library(MNNElastic OBJECT ${MNN_Elastic_SRC})

target_include_directories(MNNElastic PUBLIC
    ${CMAKE_CURRENT_LIST_DIR}
    ${CMAKE_CURRENT_LIST_DIR}/..)

# Header-only symbol for downstream callers — used to #ifdef MNN_USE_ELASTIC
# around the integration hooks in Stage 3 so default builds are unaffected.
target_compile_definitions(MNNElastic PUBLIC MNN_USE_ELASTIC=1)
