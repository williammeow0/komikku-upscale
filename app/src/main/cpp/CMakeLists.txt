cmake_minimum_required(VERSION 3.18)
project(komikku-upscale)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(NCNN_SDK_DIR "${NCNN_SDK_DIR}" CACHE PATH "Path to ncnn Android Vulkan SDK")
if(NOT NCNN_SDK_DIR AND DEFINED ENV{NCNN_SDK_DIR})
    set(NCNN_SDK_DIR "$ENV{NCNN_SDK_DIR}")
endif()

if(NOT NCNN_SDK_DIR)
    message(FATAL_ERROR "NCNN_SDK_DIR is not set.")
endif()

set(ncnn_DIR "${NCNN_SDK_DIR}/${ANDROID_ABI}/lib/cmake/ncnn")
find_package(ncnn REQUIRED)

file(GLOB GLSLC_CANDIDATES
    "${ANDROID_NDK}/shader-tools/*/glslc"
    "${ANDROID_NDK}/shader-tools/*/glslc.exe"
)
if(GLSLC_CANDIDATES)
    list(GET GLSLC_CANDIDATES 0 GLSLC_EXECUTABLE)
else()
    find_program(GLSLC_EXECUTABLE glslc REQUIRED)
endif()

set(GENERATED_SHADER_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated-shaders")
file(MAKE_DIRECTORY "${GENERATED_SHADER_DIR}")

set(FUSED_PREPROC_SHADER "${CMAKE_CURRENT_SOURCE_DIR}/waifu2x_fused_preproc.comp")
set(FUSED_POSTPROC_SHADER "${CMAKE_CURRENT_SOURCE_DIR}/waifu2x_fused_postproc.comp")
set(FUSED_SHADER_OUTPUTS
    "${GENERATED_SHADER_DIR}/waifu2x_fused_preproc_fp16.inc"
    "${GENERATED_SHADER_DIR}/waifu2x_fused_postproc_fp16.inc"
    "${GENERATED_SHADER_DIR}/waifu2x_fused_preproc_fp32.inc"
    "${GENERATED_SHADER_DIR}/waifu2x_fused_postproc_fp32.inc"
)

add_custom_command(
    OUTPUT ${FUSED_SHADER_OUTPUTS}
    COMMAND "${GLSLC_EXECUTABLE}" -g -fshader-stage=compute --target-env=vulkan1.0 -DFUSED_FP16=1 -mfmt=c "${FUSED_PREPROC_SHADER}" -o "${GENERATED_SHADER_DIR}/waifu2x_fused_preproc_fp16.inc"
    COMMAND "${GLSLC_EXECUTABLE}" -g -fshader-stage=compute --target-env=vulkan1.0 -DFUSED_FP16=1 -mfmt=c "${FUSED_POSTPROC_SHADER}" -o "${GENERATED_SHADER_DIR}/waifu2x_fused_postproc_fp16.inc"
    COMMAND "${GLSLC_EXECUTABLE}" -g -fshader-stage=compute --target-env=vulkan1.0 -mfmt=c "${FUSED_PREPROC_SHADER}" -o "${GENERATED_SHADER_DIR}/waifu2x_fused_preproc_fp32.inc"
    COMMAND "${GLSLC_EXECUTABLE}" -g -fshader-stage=compute --target-env=vulkan1.0 -mfmt=c "${FUSED_POSTPROC_SHADER}" -o "${GENERATED_SHADER_DIR}/waifu2x_fused_postproc_fp32.inc"
    DEPENDS "${FUSED_PREPROC_SHADER}" "${FUSED_POSTPROC_SHADER}"
    VERBATIM
)
add_custom_target(upscale-fused-shaders DEPENDS ${FUSED_SHADER_OUTPUTS})

add_library(komikku_upscale SHARED
    waifu2x.cpp
    anime4k.cpp
    upscale_jni.cpp
)
add_dependencies(komikku_upscale upscale-fused-shaders)

target_include_directories(komikku_upscale PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${GENERATED_SHADER_DIR}
)

target_link_libraries(komikku_upscale
    ncnn
    android
    log
    jnigraphics
    GLESv3
    EGL
)
