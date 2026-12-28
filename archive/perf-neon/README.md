# perf-neon — s134 NEON SDOT kernel design (Dimensity 7050)

Design + reference kernel, no phone access: performance numbers in
`DESIGN.md` are modeled and labeled; correctness is checked on x86
[VM] via portable NEON emulation plus a clang aarch64 syntax-check
of the real intrinsics path.

Run: `sh run.sh` (oracle check + syntax-check).

Files: `DESIGN.md` (kernel shape, s135 repack contract, Rattle
aarch64 surface, modeled roofline vs Mali-G68/3450U),
`neon_kernel.h` (Q4_K/Q6_K block dots), `test_neon.c` (scalar
oracle, exact S/M/T), `run.sh`.
