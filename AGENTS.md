# AGENTS.md
Rules for AI agents working in this repository.
- Read `docs/design.md` and the note for the subsystem you touch before you write code.
- Design the end state first. If something similar exists, reuse it or make it shared.
- Flag odd numbers (numbers that disagree with the data size, with other runs, or with earlier results) with their suspected cause.
- Never loosen a tolerance to make a test pass. Fix the code or explain the failure.
- Make new commits; never rewrite pushed history. Sign off every commit (`git commit -s`).
- No private information here: no hosts, addresses, home paths, credentials, or personal details.
- Do not copy code from other engines. Credit ideas in `CREDITS.md` as `repo@sha:path`.
- Keep files short and readable: a person must be able to follow every subsystem.
- Run `toolchain/run.sh cargo xtask rules` before you finish. Never use `--no-verify`.
