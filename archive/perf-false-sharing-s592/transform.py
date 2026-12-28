#!/usr/bin/env python3
"""s592 FS-11 fix: archived threaded candidate -> argmax_slots
padded to one 64B span each + 7-u64 pad before (slot0 at
source-order offset 320). Anchor-asserted, archive untouched.
Usage: transform.py [patched|unpatched]"""
import pathlib, sys
HERE = pathlib.Path(__file__).parent
mode = sys.argv[1] if len(sys.argv) > 1 else "patched"
s = (HERE.parent / "archive/engine-v19-kvauto-threaded/engine.rt").read_text()
if mode == "patched":
    def rep(old, new):
        global s
        assert s.count(old) == 1, (s.count(old), old[:70])
        s = s.replace(old, new)
    rep("    argmax_slots: [AtomicU64; 8], // kind9 result per worker idx",
        "    _pad_slots: [u64; 7], // s592: slot0 to 64B boundary\n"
        "    argmax_slots: [[AtomicU64; 8]; 8], // s592 FS-11: one 64B span/worker")
    rep("""        argmax_slots: [AtomicU64::new(0), AtomicU64::new(0),
                       AtomicU64::new(0), AtomicU64::new(0),
                       AtomicU64::new(0), AtomicU64::new(0),
                       AtomicU64::new(0), AtomicU64::new(0)],""",
        """        _pad_slots: [0; 7],
        argmax_slots: [[AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)],
                       [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)],
                       [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)],
                       [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)],
                       [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)],
                       [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)],
                       [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)],
                       [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)]],""")
    rep("        pool.argmax_slots[idx].store(",
        "        pool.argmax_slots[idx][0].store(")
    rep("    let packed0 = pool.argmax_slots[0].load(Ordering::Acquire);",
        "    let packed0 = pool.argmax_slots[0][0].load(Ordering::Acquire);")
    rep("        let packed = pool.argmax_slots[i].load(Ordering::Acquire);",
        "        let packed = pool.argmax_slots[i][0].load(Ordering::Acquire);")
(HERE / f"engine_{mode}.rt").write_text(s)
print("wrote", mode)
