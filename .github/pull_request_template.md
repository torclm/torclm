## What and why

<!-- One concern per pull request. Say what changes and why, for a reader who was not there. -->

## Checklist

- [ ] Every commit is signed off (`git commit -s`).
- [ ] `toolchain/run.sh cargo xtask rules` passes, and so do format, clippy and the CPU tests.
- [ ] Kernel change: parity test against a float64 reference with a planted failing case; micro-benchmark against the roofline; resource-gate entry; short note.
- [ ] Engine change: tests that would fail without it.
- [ ] Lossy option: measured gain and quality change, with the command that produced them; off by default.
- [ ] No private information, no secret, no code copied from another engine (ideas are credited in `CREDITS.md`).
- [ ] If AI wrote part of this, I say so here and I answer for every line.
