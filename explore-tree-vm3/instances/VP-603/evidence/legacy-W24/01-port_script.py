import sys, io
p = "/home/wzh/go/cannjudge/lstsq/work/W24-V603-vecaxpy/code/op_kernel/linalg_lstsq.cpp"
s = open(p, encoding="utf-8").read()

# 1) 事件定义
old1 = """        const event_t evD = EVENT_ID2;
        AscendC::DataCopyPadExtParams<float> pad0(false, 0, 0, 0.0f);"""
new1 = """        const event_t evD = EVENT_ID2;
        // W24-V603: 向量化（S->V / V->MTE3）专用事件，自 W21-V240 移植
        const event_t evS = EVENT_ID3;
        const event_t evV = EVENT_ID4;
        AscendC::DataCopyPadExtParams<float> pad0(false, 0, 0, 0.0f);"""
assert s.count(old1) == 1, ("old1", s.count(old1))
s = s.replace(old1, new1)

# 2) ubV 清零
old2 = """            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(evR);

            const float a0 = ubCol.GetValue(j);"""
new2 = """            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(evR);

            // W24-V603: v 的 [0, j) 必须为 0，才能用「从 0 开始、长度 mA」的 32B 对齐向量指令
            //   （自 W21-V240 移植；ubV[0,j) 无跨列用途，每列在下方 vtv>0 分支内重写 [j,mA)）
            for (uint32_t i = 0; i < mA; ++i) { ubV.SetValue(i, 0.0f); }
            const float a0 = ubCol.GetValue(j);"""
assert s.count(old2) == 1, ("old2", s.count(old2))
s = s.replace(old2, new2)

# 3) 两处标量循环 -> Axpy
old3 = """                    for (uint32_t i = j; i < mA; ++i) {
                        ubC.SetValue(i, ubC.GetValue(i) - ubV.GetValue(i) * w);
                    }
                    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(evW);
                    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(evW);"""
new3 = """                    // W24-V603: 向量化 c -= v*w（Axpy，Level-2；自 W21-V240 移植），替代逐元素标量循环
                    //   ubV[0,j)==0 ⇒ [0,j) 段 c 逐位不变（c - 0*w 保持原值）；整段 [0,mA) 32B 对齐
                    AscendC::SetFlag<AscendC::HardEvent::S_V>(evS);
                    AscendC::WaitFlag<AscendC::HardEvent::S_V>(evS);
                    AscendC::Axpy(ubC, ubV, -w, (int32_t)mA);
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(evV);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(evV);"""
assert s.count(old3) == 2, ("old3", s.count(old3))
s = s.replace(old3, new3)

open(p, "w", encoding="utf-8").write(s)
print("ok: 3 edits applied (1+1+2 sites)")
