cmake_minimum_required(VERSION 3.15)
project(superpoint VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(DEVICE "C1200" CACHE STRING "Target device: C1200 or A1000B")
set(BSNNRT_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/usr" CACHE PATH "BSNNRT SDK root containing include/bsnn.h and lib64/libbsnnrt.so")

find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs highgui)
find_package(Threads REQUIRED)

find_path(BSNNRT_INCLUDE_DIR NAMES bsnn.h
  HINTS "${BSNNRT_ROOT}/include" "${BSNNRT_ROOT}/usr/include" NO_DEFAULT_PATH NO_CMAKE_FIND_ROOT_PATH)
find_library(BSNNRT_LIBRARY NAMES bsnnrt
  HINTS "${BSNNRT_ROOT}/lib64" "${BSNNRT_ROOT}/lib" "${BSNNRT_ROOT}/usr/lib64" "${BSNNRT_ROOT}/usr/lib"
  NO_DEFAULT_PATH NO_CMAKE_FIND_ROOT_PATH)

if(NOT BSNNRT_INCLUDE_DIR OR NOT BSNNRT_LIBRARY)
  message(FATAL_ERROR "BSNNRT SDK not found under ${BSNNRT_ROOT}; expected include/bsnn.h and lib64/libbsnnrt.so")
endif()

file(GLOB sources CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp")
add_executable(superpoint ${sources})
set_target_properties(superpoint PROPERTIES SKIP_BUILD_RPATH TRUE)

target_include_directories(superpoint PRIVATE
  ${BSNNRT_INCLUDE_DIR}
  ${CMAKE_CURRENT_SOURCE_DIR}/src
  ${OpenCV_INCLUDE_DIRS}
)
target_compile_options(superpoint PRIVATE $<$<CONFIG:Release>:-O3>)
target_link_libraries(superpoint PRIVATE ${OpenCV_LIBS} ${BSNNRT_LIBRARY} Threads::Threads)
target_link_options(superpoint PRIVATE $<$<CONFIG:Release>:-s>)

set(_SDK_SYSROOT "${CMAKE_SYSROOT}")
if(NOT _SDK_SYSROOT AND DEFINED ENV{SDKTARGETSYSROOT})
  set(_SDK_SYSROOT "$ENV{SDKTARGETSYSROOT}")
endif()
if(_SDK_SYSROOT)
  foreach(_rpath_dir
      "${_SDK_SYSROOT}/usr/lib/aarch64-linux-gnu/atlas"
      "${_SDK_SYSROOT}/usr/lib/aarch64-linux-gnu/blas"
      "${_SDK_SYSROOT}/usr/lib/aarch64-linux-gnu/lapack"
      "${_SDK_SYSROOT}/usr/lib/aarch64-linux-gnu/openblas-pthread"
      "${_SDK_SYSROOT}/usr/lib/aarch64-linux-gnu/openblas-serial"
      "${_SDK_SYSROOT}/usr/lib/aarch64-linux-gnu"
      "${_SDK_SYSROOT}/lib"
  )
    if(IS_DIRECTORY "${_rpath_dir}")
      target_link_options(superpoint PRIVATE "-Wl,-rpath-link,${_rpath_dir}")
    endif()
  endforeach()
endif()

string(TOLOWER "${DEVICE}" _DEV_LOWER)
if(_DEV_LOWER MATCHES "^a1000")
  set(_TARGET_SUFFIX "a1000")
else()
  set(_TARGET_SUFFIX "c1200")
endif()
add_custom_command(TARGET superpoint POST_BUILD
  COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_CURRENT_SOURCE_DIR}/../prebuild"
  COMMAND ${CMAKE_COMMAND} -E copy "$<TARGET_FILE:superpoint>"
          "${CMAKE_CURRENT_SOURCE_DIR}/../prebuild/superpoint-${_TARGET_SUFFIX}"
)
