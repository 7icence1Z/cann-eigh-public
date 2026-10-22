#!/usr/bin/env python3
"""VP-209: print true IEEE-754 float32 bits for the hand-listed candidate values."""
import struct

def bits(x):
    return "0x%08x" % struct.unpack(">I", struct.pack(">f", x))[0]

sets = {
    "K2_invR": {"c0": -100.0, "c1": 100.0, "c6": 99.9999924, "c8": 100.0},
    "K5_delta": {"c0": 7.14306978e-08, "c1": 2.571627e-08,
                 "c6": 5.9506398e-08, "c8": 2.01842916e-08},
    "K7_Bnorm": {"c0": 1.0691148, "c1": 0.847174883,
                 "c6": 1.08460093, "c8": 1.23597217},
}
for name, d in sets.items():
    print(name)
    for k, v in d.items():
        print(f"  {k}: {v!r} -> {bits(v)}")
