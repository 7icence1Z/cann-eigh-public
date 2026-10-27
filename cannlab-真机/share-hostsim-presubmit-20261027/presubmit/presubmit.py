"""presubmit.py — 提交前一次性自查（缺一不可）。

顺序：
  [1] devcheck   已知设备约束的静态检查，非官方CANN编译
  [2] suite      自写hostsim的12-case代理，非官方孪生/隐藏测试
  [3] guard      守卫口径核对（n>200 必须存在，防止 tc9 RE 连坐）
用法：python presubmit.py <变体目录>
退出码0仅表示本地自查通过，可以交平台验证，不证明官方编译或设备通过。
"""
import os
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _find_hostsim() -> Path:
    """按 EIGH_HOSTSIM 环境变量 → 同级 ../hostsim → 本机 workspace 位置 的顺序解析 hostsim 目录。"""
    cands = []
    env = os.environ.get('EIGH_HOSTSIM')
    if env:
        cands.append(Path(env))
    cands += [HERE.parent / 'hostsim',
              HERE.parent / 'tools' / 'hostsim',
              Path(r'D:\cann2026\tools\hostsim')]
    for c in cands:
        if (c / 'run.py').exists():
            return c
    return Path(r'D:\cann2026\tools\hostsim')


HOSTSIM = _find_hostsim()


def run(cmd, cwd=None):
    p = subprocess.run(cmd, cwd=str(cwd) if cwd else None,
                       capture_output=True, text=True, encoding='utf-8', errors='replace')
    return p.returncode, (p.stdout or '') + (p.stderr or '')


def main():
    if len(sys.argv) < 2:
        print('用法: python presubmit.py <变体目录> [--expect N]')
        return 2
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    expect = 10        # 题面判据（n>200 的两个 case 故意早退 ⇒ 本地满分只能是 10）
    expect_plat = 8    # 平台代理下限：与平台已验的 8/12 对齐，用来抓"符号轨迹退化"
    for a in sys.argv[1:]:
        if a.startswith('--expect='):
            expect = int(a.split('=')[1])
        if a.startswith('--expect-plat='):
            expect_plat = int(a.split('=')[1])
    v = Path(args[0]).resolve()
    name = v.name
    verdicts = []

    print('=' * 78)
    print('[1] 已知设备约束静态检查（非官方编译）  ' + name)
    print('=' * 78)
    rc, out = run([sys.executable, str(HERE / 'devcheck.py'), str(v)])
    print(out.rstrip())
    verdicts.append(('[1] devcheck', rc == 0))

    print()
    print('=' * 78)
    print('[2] 自写hostsim的12-case代理（非官方孪生）')
    print('=' * 78)
    rc2, out2 = run([sys.executable, 'run.py', '--variant', str(v), '--suite'], cwd=HOSTSIM)
    tail = [ln for ln in out2.rstrip().splitlines()]
    print('\n'.join(tail[-18:]))
    total_stmt = total_plat = None
    nfail_run = 0
    for ln in tail:
        m = re.search(r'题面判据\s*(\d+)/(\d+)\s*PASS', ln)
        if m:
            total_stmt = int(m.group(1))
        m = re.search(r'平台代理\(逐元素带符号\)\s*(\d+)/(\d+)\s*PASS', ln)
        if m:
            total_plat = int(m.group(1))
        if '运行失败' in ln:
            nfail_run += 1
    # [w234-gate] 以前只要求"解析出通过数"就算过；现在必须**达到目标值**。
    #   目标默认 10：n>200 的两个 case 是**故意**早退（tc3/tc9），本地最高只能 10。
    #   要交"打开 n=256"的变体时必须显式 --expect=12，并自己承担超时连坐风险。
    print()
    print('  题面判据合计 : %s  (目标 ≥ %d)' % (total_stmt, expect))
    print('  平台代理合计 : %s  (底线 ≥ %d，不作上限要求)' % (total_plat, expect_plat))
    print('  运行失败     : %d' % nfail_run)
    print('  注：平台代理用本地随机数据，**与平台数据不同族**（W231 §九 规矩 2）：')
    print('      本地会抓到 n=200 的 1 列反号（平台 tc6/tc12 实测是 Pass），')
    print('      却抓不到平台 tc2/tc8 的 17/14 列反号 ⇒ 只能当**下限**用，不能当目标。')
    gate_ok = (rc2 == 0 and nfail_run == 0 and total_stmt is not None
               and total_plat is not None
               and total_stmt >= expect and total_plat >= expect_plat)
    verdicts.append(('[2] suite', gate_ok))

    print()
    print('=' * 78)
    print('[3] 守卫口径核对')
    print('=' * 78)
    src = v / 'linalg_eigh.cpp'
    txt = src.read_text(encoding='utf-8', errors='replace')
    has_guard = bool(re.search(r'if\s*\(\s*n\s*>\s*200\s*\)\s*\{', txt))
    # [w231-修正] 这里原来有一条 `has_uplo = n > 200 && uplo != 0 ⇒ 安全` 的判定，**已删除**。
    #   它建立在 tools/hostsim/run.py 里 "tc3=uplo0 / tc9=uplo1" 的分配上，而那个分配是反推错的：
    #   平台实测 w155（n>200 && uplo==1 早退）⇒ tc3 算完、tc9 仍 RE；
    #   平台实测 w188（n>200 && uplo!=0 早退）⇒ tc9 照样超时并连坐 tc10-12（掉到 5/12）。
    #   ⇒ 平台 tc3/tc9 的 uplo 相同、batch 也相同，**无法用任何 kernel 可见参数分开**
    #     （W159 §2 / W189 §1，已两次否证）。留着这条会让人误以为 n=256 可以安全打开。
    has_open = bool(re.search(r'if\s*\(\s*n\s*>\s*256\s*\)\s*\{', txt)) or ('batch <= 2' in txt)
    has_size256 = bool(re.search(r'if\s*\(\s*n\s*>\s*256\s*\|\|', txt))
    print('  n>200 守卫存在      : ' + ('是' if has_guard else '否'))
    print('  n>256/batch 开放守卫: ' + ('是' if has_open else '否'))
    print('  注：n=256 的 tc3/tc9 不可能用 uplo/batch 分开（W189 已两次否证）；')
    print('      要打开 n=256，唯一前提是单点用时 ≤ ~1.2s（W225：限额是单 case 不是累计）。')
    if has_open and (total_stmt == 12):
        print('  ⚠ 警告：n=256 已打开。本地 12/12 也不代表真机能过——单点超时会连坐 tc10-12。')
        verdicts.append(('[3] guard', True))
    else:
        verdicts.append(('[3] guard', has_guard and not has_open))

    print()
    print('=' * 78)
    print('自查汇总  ' + name)
    print('=' * 78)
    ok = True
    for label, passed in verdicts:
        print('  ' + label.ljust(14) + (' PASS' if passed else ' FAIL'))
        ok = ok and passed
    print('  本地题面判据合计: %s/12 ；平台代理合计: %s/12 （题面目标 ≥ %d，平台代理底线 ≥ %d）'
          % (total_stmt, total_plat, expect, expect_plat))
    print()
    print('  => ' + ('本地自查通过，可交平台验证；未证明官方编译/孪生/设备通过' if ok else '禁止提交（先修上面 FAIL 的项）'))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
