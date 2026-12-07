source /home/developer/Ascend/ascend-toolkit/set_env.sh
B=/mnt/workspace/bd20
K=$B/code/op_kernel/linalg_eigh.cpp
TAG=$1
SRC=$B/ab775/${TAG}_k.cpp
if [ ! -f "$SRC" ]; then echo "NO_SUCH_TAG $TAG ($SRC)"; exit 3; fi
cp -f "$SRC" "$K"
echo "[tag] $TAG"
md5sum "$K"
cmake --build $B/build -j6 > /tmp/bl_$TAG.log 2>&1
BRC=$?
if [ $BRC -ne 0 ]; then
  echo "BUILD_FAIL rc=$BRC"
  grep -Ei "error" /tmp/bl_$TAG.log | head -20
  exit 4
fi
tail -1 /tmp/bl_$TAG.log
cmake --install $B/build > /dev/null 2>&1
cp -rf $B/build/tmp/vendors/custom/. $B/tmp/vendors/custom/
mkdir -p $B/tmp/vendors/custom/op_impl/ai_core/tbe/op_tiling/lib/linux/aarch64
cp -f $B/build/op_host/libcustom_ascendc_cust_optiling.so \
      $B/tmp/vendors/custom/op_impl/ai_core/tbe/op_tiling/lib/linux/aarch64/libcust_opmaster_rt2.0.so
export ASCEND_CUSTOM_OPP_PATH=$B/tmp/vendors/custom
export LD_LIBRARY_PATH=$B/build/lib:$B/build/op_host:$B/build/autogen:$ASCEND_HOME_PATH/lib64:${LD_LIBRARY_PATH}
cd $B
for NA in "16 1" "15 1" "64 1" "50 1"; do
  set -- $NA
  ./build/test_exact $1 $2 1 L 20 > /tmp/ob_${TAG}_$1.txt 2>&1
  echo "[n=$1]"
  grep -E "DECOMP" /tmp/ob_${TAG}_$1.txt | tail -1
  grep -E "RESULT" /tmp/ob_${TAG}_$1.txt | tail -1
  grep -Ei "507|nonfinite|error" /tmp/ob_${TAG}_$1.txt | head -1
done
echo "### BENCH $TAG DONE"
