# CMakeLists.txt —— 合成同步探针（kernel-launch 模式，CANN >= 8.0）
#
# 编译：
#   mkdir -p build && cd build
#   cmake .. -DSOC_VERSION=Ascend910B2 -DASCEND_CANN_PACKAGE_PATH=$ASCEND_HOME_PATH
#   cmake --build . -j
#
# 注：SOC_VERSION 的合法取值 = $ASCEND_HOME_PATH/compiler/data/platform_config/ 下的
#     *.ini 文件名（去掉 .ini）。租的机器是 910B2 就用 Ascend910B2；不确定时先
#     ls 一眼那个目录，不要猜。

cmake_minimum_required(VERSION 3.16)
project(probe_sync CXX)

if(NOT DEFINED ASCEND_CANN_PACKAGE_PATH)
    if(DEFINED ENV{ASCEND_HOME_PATH})
        set(ASCEND_CANN_PACKAGE_PATH $ENV{ASCEND_HOME_PATH})
    else()
        set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/ascend-toolkit/latest")
    endif()
endif()

if(NOT DEFINED SOC_VERSION)
    set(SOC_VERSION "Ascend910B2")
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wall -Wextra")

# ---- AscendC 的 cmake 工具链 ----
set(ASCENDC_CMAKE_DIR "")
foreach(_d
        "${ASCEND_CANN_PACKAGE_PATH}/compiler/tikcpp/ascendc_kernel_cmake"
        "${ASCEND_CANN_PACKAGE_PATH}/tools/tikcpp/ascendc_kernel_cmake")
    if(EXISTS "${_d}/ascendc.cmake")
        set(ASCENDC_CMAKE_DIR "${_d}")
    endif()
endforeach()

if(ASCENDC_CMAKE_DIR STREQUAL "")
    message(FATAL_ERROR
        "找不到 ascendc.cmake。请先执行 `ls ${ASCEND_CANN_PACKAGE_PATH}/compiler/tikcpp/` "
        "与 `ls ${ASCEND_CANN_PACKAGE_PATH}/tools/tikcpp/`，把实际路径用 "
        "-DASCENDC_CMAKE_DIR=<路径> 传进来。")
endif()

message(STATUS "ASCENDC_CMAKE_DIR = ${ASCENDC_CMAKE_DIR}")
message(STATUS "SOC_VERSION       = ${SOC_VERSION}")
include(${ASCENDC_CMAKE_DIR}/ascendc.cmake)

# ---- kernel 库（自动生成 probe_sync_do(...) 入口）----
ascendc_library(probe_sync_kernels SHARED ${CMAKE_CURRENT_SOURCE_DIR}/probe_sync.cpp)

# ---- host 可执行 ----
add_executable(probe_main ${CMAKE_CURRENT_SOURCE_DIR}/main.cpp)

target_include_directories(probe_main PRIVATE ${ASCEND_CANN_PACKAGE_PATH}/include)
target_link_directories(probe_main PRIVATE ${ASCEND_CANN_PACKAGE_PATH}/lib64)

# 只链接运行时（不用 aclnn / opp，因为没有算子包、没有 tiling）
find_library(ASCENDCL_LIB ascendcl PATHS ${ASCEND_CANN_PACKAGE_PATH}/lib64 NO_DEFAULT_PATH)
if(NOT ASCENDCL_LIB)
    set(ASCENDCL_LIB ascendcl)
endif()

target_link_libraries(probe_main PRIVATE probe_sync_kernels ${ASCENDCL_LIB})

# 生成的 libprobe_sync_kernels.so 与可执行同目录，保证直接 ./probe_main 能找到
set_target_properties(probe_main PROPERTIES
    BUILD_WITH_INSTALL_RPATH TRUE
    INSTALL_RPATH "$ORIGIN"
    BUILD_RPATH "$ORIGIN")
