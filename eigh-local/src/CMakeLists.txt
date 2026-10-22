# eigh 算子工程（Ascend C）· CANN 9.0.0 / 910B(dav-2201)
cmake_minimum_required(VERSION 3.16)
project(eigh LANGUAGES CXX)

# CANN 工具链（需先 source /home/wzh/go/ascend/cann/set_env.sh）
if(NOT DEFINED ASCEND_TOOLKIT_HOME)
  set(ASCEND_TOOLKIT_HOME $ENV{ASCEND_TOOLKIT_HOME})
endif()
if(ASCEND_TOOLKIT_HOME)
  set(ASCEND_HOME_PATH ${ASCEND_TOOLKIT_HOME})
  include(${ASCEND_TOOLKIT_HOME}/lib64/cmake/ascendc.cmake OPTIONAL)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 运行域：cpu = CPU 域孪生调试（精度验证）；npu = 真机（性能）
set(CMAKE_ASC_RUN_MODE "cpu" CACHE STRING "cpu | npu")
set(CMAKE_ASC_ARCHITECTURES "dav-2201" CACHE STRING "910B=dav-2201")
message(STATUS "eigh: RUN_MODE=${CMAKE_ASC_RUN_MODE} ARCH=${CMAKE_ASC_ARCHITECTURES}")

add_compile_definitions(EIGH_RUN_MODE_${CMAKE_ASC_RUN_MODE})

# kernel（Ascend C 核函数）
add_library(eigh_kernel SHARED op_kernel/eigh_kernel.cpp)
target_include_directories(eigh_kernel PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel
  ${CMAKE_CURRENT_SOURCE_DIR}/op_host)

# host + api（传统算子工程形态；若平台为 npu_kernel_dev 则不需要此项）
add_library(eigh_host SHARED op_host/eigh.cpp op_host/eigh_tiling.cpp)
target_include_directories(eigh_host PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/op_host)

# CPU 域孪生调试可执行（把 kernel 当普通函数跑，链接 tikicpulib）
if(CMAKE_ASC_RUN_MODE STREQUAL "cpu")
  add_executable(eigh_cpu_twin tests/cpu_twin_main.cpp
                               op_kernel/eigh_kernel.cpp
                               op_host/eigh_tiling.cpp)
  target_include_directories(eigh_cpu_twin PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel ${CMAKE_CURRENT_SOURCE_DIR}/op_host)
endif()
