cmake_minimum_required(VERSION 3.24)
set(CMAKE_CUDA_ARCHITECTURES "120" CACHE STRING "Target NVIDIA Blackwell CUDA SM architecture (e.g. 100, 120)")
project(poodle_cpp LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

find_package(CUDAToolkit REQUIRED)

add_library(poodle_core STATIC
    src/gguf.cpp
    src/kernels.cu
    src/vision.cu
    src/engine.cu
)

target_include_directories(poodle_core PUBLIC src)
target_link_libraries(poodle_core PUBLIC CUDA::cudart CUDA::cublas CUDA::cublasLt)
if(MSVC)
    target_compile_options(poodle_core PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:/O2 /W3 /wd4819>
        $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math -Xcompiler /wd4819 -lineinfo>
    )
else()
    target_compile_options(poodle_core PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall>
        $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math -lineinfo>
    )
endif()

add_executable(poodle_cli src/main.cpp)
target_link_libraries(poodle_cli PRIVATE poodle_core)
if(MSVC)
    target_compile_options(poodle_cli PRIVATE /O2 /W3 /wd4819)
endif()

add_library(poodle_engine SHARED src/c_api.cpp)
target_link_libraries(poodle_engine PRIVATE poodle_core)
if(MSVC)
    target_compile_options(poodle_engine PRIVATE /O2 /W3 /wd4819)
endif()
