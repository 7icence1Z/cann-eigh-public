cmake_minimum_required(VERSION 3.16.0)

project(custom_project)

if(NOT DEFINED CANNJUDGE_COMPILE_JOBS)
    set(CANNJUDGE_COMPILE_JOBS 4)
endif()

set(ASCEND_COMPUTE_UNIT ascend910b)
find_package(ASC REQUIRED)

set(package_name custom)

# [W525] 替代形态开关（默认 OFF，出货形态就是默认值）：
#   EIGH_N200_BLOCKDIM20=ON  把并行形状的 blockDim 从 GetCoreNumAiv()（=40，P1 满核）
#   降回 20，并同时关闭核间屏障（20 != 核心数 ⇒ 开屏障会永久挂死）。
#   用法：cmake -S . -B build -DEIGH_N200_BLOCKDIM20=ON
option(EIGH_N200_BLOCKDIM20 "n=65..200 use 20 blocks and NO inter-core barrier" OFF)
if(EIGH_N200_BLOCKDIM20)
    add_compile_definitions(EIGH_N200_BLOCKDIM20)
    message(STATUS "[W525] EIGH_N200_BLOCKDIM20=ON: blockDim 20, parOk=false")
endif()

npu_op_package(${package_name}
    TYPE RUN
    CONFIG
        INSTALL_PATH ${CMAKE_BINARY_DIR}
)

add_subdirectory(op_host)
add_subdirectory(op_kernel)
