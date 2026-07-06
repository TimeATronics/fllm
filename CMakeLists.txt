cmake_minimum_required(VERSION 3.20)
# Use CXX only for now. When Fortran modules are ready:
# change to: project(fllm CXX Fortran)
project(fllm CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ============================================================
# Dependencies
# ============================================================

# nlohmann_json (from vcpkg)
find_package(nlohmann_json CONFIG REQUIRED)

# OpenBLAS (bundled in lib/openblas/)
set(OPENBLAS_DIR "${CMAKE_SOURCE_DIR}/lib/openblas")
set(OPENBLAS_INCLUDE "${OPENBLAS_DIR}/include")
set(OPENBLAS_LIB "${OPENBLAS_DIR}/lib")
set(OPENBLAS_BIN "${OPENBLAS_DIR}/bin")
message(STATUS "OpenBLAS: include=${OPENBLAS_INCLUDE}, lib=${OPENBLAS_LIB}, bin=${OPENBLAS_BIN}")

# ============================================================
# C++ sources
# ============================================================

set(FLLM_SOURCES
    src/main.cpp
    src/config_loader.cpp
    src/safetensors_mapper.cpp
    src/tokenizer.cpp
    src/sampler.cpp
    src/inference.cpp
)

set(FLLM_HEADERS
    include/types.hpp
    include/config_loader.hpp
    include/safetensors_mapper.hpp
    include/tokenizer.hpp
    include/sampler.hpp
    include/inference.hpp
)

add_executable(fllm ${FLLM_SOURCES} ${FLLM_HEADERS})

target_include_directories(fllm PRIVATE
    ${CMAKE_SOURCE_DIR}/include
    ${OPENBLAS_INCLUDE}
)

# Use MinGW-compatible import library for OpenBLAS
if(MINGW)
    set(OPENBLAS_IMPLIB "${OPENBLAS_LIB}/libopenblas.dll.a")
else()
    set(OPENBLAS_IMPLIB "${OPENBLAS_LIB}/libopenblas.lib")
endif()

target_link_libraries(fllm PRIVATE
    nlohmann_json::nlohmann_json
    ${OPENBLAS_IMPLIB}
)

# Copy OpenBLAS DLL to output directory (Windows)
if(WIN32 AND OPENBLAS_BIN)
    add_custom_command(TARGET fllm POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${OPENBLAS_BIN}/libopenblas.dll"
            "$<TARGET_FILE_DIR:fllm>"
        COMMENT "Copying OpenBLAS DLL to output directory"
    )
endif()

# ============================================================
# Fortran module (optional — comment out if no Fortran compiler)
# ============================================================

# When you're ready to add Fortran, uncomment:
# set(FLLM_FORTRAN_SOURCES
#     fortran/mod_types.f90
#     fortran/mod_math.f90
#     fortran/mod_attention.f90
#     fortran/mod_interface.f90
# )
# target_sources(fllm PRIVATE ${FLLM_FORTRAN_SOURCES})

# ============================================================
# Tests (built separately)
# ============================================================

# TODO: add test targets here
# enable_testing()
# add_test(...)
