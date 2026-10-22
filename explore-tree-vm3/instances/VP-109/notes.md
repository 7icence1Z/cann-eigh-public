# VP-109 notes · W13-V95-allbarrier 复核

- 复核方式：只读 diff + 变体 KERNEL_SRC 的 CPU 仿真（未改 work/、submit/，未提交平台）。
- J1：11 个 hunk；23 对 SetFlag/WaitFlag 确实全换成 PipeBarrier<PIPE_ALL>（submit 23/23 → 变体 0/0 + 23），
  但 hunk#1 额外把 `blk>=mUsed return; b=blk;b+=mUsed` 改成 `blk!=0 return; b=0..mBatch`（多核→单核全量）。
  这就是 FAIL 的唯一原因：第二变量会主导真机 pr，污染「pr 改善⇒flag 残留根因」的归因。
- J2：`local/cpu_sim/_tmp_build_W13-V95-allbarrier.sh --build-only` rc=0（现有脚本已把 KERNEL_SRC 指向该变体）。
- J3：`--m=32 --n=16 --k=4 --batch=4 --cores=4` rc=0，bad_sol=0/bad_res=0 => PASS。
- J3 负对照：/tmp 副本把循环改成只写前 3 个 batch，实测 bad_sol=64 = 16*4（未写元素数）、bad_res=4=k，证明 harness 检测有效。
- J4：逐 buffer 上界核对（ubRow/ubT=max(8n,8k)、ubSol=align8(nk)、mWs=2n·mp·batch+2k·mp·batch 等），替换不改索引 → 无新增越界。
- 复现命令：`VM3_VP=VP-109 LSTSQ_CPU_SIM_OUT=/tmp/vm3-VP-109-build bash local/cpu_sim/_tmp_build_W13-V95-allbarrier.sh --m=32 --n=16 --k=4 --batch=4 --cores=4`
- 坑：仿真脚本硬编码 KERNEL_SRC（不能靠环境变量切换变体），本波用 `_tmp_build_W13-V95-allbarrier.sh`；产物全部落 /tmp/vm3-VP-109-*。
- 建议：另做单变量 V95b（仅替换 flag，保留多核均分）再上真机，否则 pr 无法解释。
