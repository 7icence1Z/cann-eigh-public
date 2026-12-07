# -*- coding: utf-8 -*-
"""mkperm.py -- 只补建改动 2 的两个变体，**不碰**其他 var_ 目录
（driver.py 可能正在跑，重跑 mkvariants.py 会 rmtree 掉正在被编译的目录）。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mkvariants import (  # noqa: E402
    PITCH_DELS, PITCH_EDITS, PERM_DELS, PERM_EDITS, build,
)

build("perm", PERM_EDITS, PERM_DELS)
build("pitchperm", PITCH_EDITS + PERM_EDITS, tuple(PITCH_DELS) + tuple(PERM_DELS))
