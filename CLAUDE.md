# CLAUDE.md

## What this project is

This is a **university assignment**: Systems Programming (SPL) 202.1.2031, Ben-Gurion University, Fall 2026, Assignment 1 ("SPL Data Center: Simulated GPU Memory Management in C++"). Submission deadline: **26/11/2026**, in pairs, via Moodle only, as `ID1_ID2.zip`.
The assignment PDF is at `../Assignment_1_SPL_2026_2027.pdf` (one folder above this project). Read it when in doubt.

## Most important rule: do not change anything unless explicitly told to

**50% of the grade is an oral exam where both students must explain every line of the code.** The goal is for the students to understand and write the code themselves.

- **Do NOT edit, create, delete, rename or "fix" any file unless the user explicitly asked for that exact change.** This includes "obvious" fixes, refactors, formatting, adding includes, fixing warnings, and implementing functions.
- Do not implement assignment code (classes, functions, Rule of 5, Makefile logic) on your own. Default role: **explain, review, point out problems, ask guiding questions, and suggest what to try**. Write the code only when the user explicitly asks for it.
- If you notice a bug or a problem, **report it and explain it**; do not fix it.
- Do not run `git commit`, `git push`, or change git configuration/remotes unless asked.
- Explain concepts clearly (memory management, Rule of 5, virtual destructors, ownership, double dispatch, `const`, references, Makefile syntax). Connect them to the "Keep in mind" questions in the PDF.
- Prefer a step-by-step approach, one small objective at a time, and wait for the user.

## Hard constraints from the assignment

- Do **not** modify `src/Main.cpp`.
- Do **not** change the signatures of the skeleton's functions, or the supplied `readConfig`, `generateTokenEmbedding`, `mixByte`, `mixString`. Added functions (any visibility) and **private** fields are allowed.
- Do not modify `include/json.hpp` (the nlohmann JSON library) or the `.devcontainer/`. Use only the C++ standard library.
- Compile with **exactly**: `g++ -Wall -Weffc++ -std=c++11 -c -Iinclude src/File.cpp -o bin/File.o` (the only flag a Makefile may add is `-g`). Link with `g++ -o bin/server bin/*.o ...`.
- Code must compile with **no errors and no warnings**, and run with **no memory leaks or errors**:
  `valgrind --leak-check=full --show-reachable=yes ./bin/server <config.json>`
- Output must match exactly the lines in the PDF (`rejected ...`, `finished ...`, `summary: ...`) and nothing else. Debug prints must be wrapped in `#ifdef DEBUG`.
- Implementations in `*.cpp`, declarations in `*.h`.
- `make clean` removes everything inside `bin/` but keeps the directory itself.
- The submitted archive may contain **only**: `bin/` (empty), `include/` (`*.h` and `json.hpp`), `src/` (`*.cpp`), `Makefile`, optional `README.md`. **Exclude** `CLAUDE.md`, `FLOWCHART.md`, `THE PLAN.md`, `configs/`, `tests/`, `.git`, `.gitignore`, `.devcontainer`, and run `make clean` before zipping.

## Keep the flow chart up to date

`FLOWCHART.md` holds the class/ownership diagram, the `step()` flow, and the block lifecycle, plus a table of what is implemented.
**After every big architecture change** (a new class, a changed ownership or copy/move design, a change in the cycle flow, in admission or in eviction), update `FLOWCHART.md` in the same piece of work and bump its "Last updated" line. Small edits inside a function do not need an update. If the user did not ask for the change itself, do not make it: tell them that the chart is out of date instead.

## Project layout

- `include/`: `Server.h`, `GPU.h`, `MemoryBlock.h`, `Request.h`, `SchedulingPolicy.h`, `Model.h`, `json.hpp`
- `src/`: `Main.cpp` (do not touch), `Server.cpp` (`readConfig` supplied), `Model.cpp` (`generateTokenEmbedding` supplied). The other `.cpp` files are for the students to write.
- `Makefile`: written by the students, **work in progress** (not finished). It will change as classes are added; each new `.cpp` file needs its own rule and a place in the link rule.
- `configs/example1.json`: an example config for testing (not part of the submission).
- `tests/`: TDD tests (not part of the submission). No test framework is allowed, so `mini_test.h` is a tiny assert-style runner, `tests/Makefile` is separate from the root one and links each test against the `.o` files the root Makefile builds in `bin/` (never `Main.o`). Written so far: `test_memory_block.cpp` (`make -C tests memory_block`) and `test_request.cpp` (`make -C tests request`), which runs the request classes against a **fake GPU** defined in the test file (`-DFAKE_GPU`) that also checks the PDF rules (an allocation consumes a reservation, no over-unreserve, no negative reference counts, no out-of-range access). When the real GPU exists, remove `-DFAKE_GPU`, link `GPU.o` and delete the fake. Add `valgrind_` in front of a test name to run it under valgrind in the container. Also written, before the code they test (so they fail until the students implement it): `test_gpu.cpp` (`make -C tests gpu`), `test_policy.cpp` (`policy`), `test_server.cpp` (`server`: scenarios, copy/move at every step, random simulations) and 19 end-to-end scenarios in `tests/e2e/` run on the real `bin/server` by `tests/run_e2e.sh` (`e2e`). The expected outputs in `tests/e2e/*.expected` were derived by hand from the PDF; `tests/e2e/README.md` lists the assumptions. `make -C tests all_tests` runs everything. These tests were validated against a throwaway reference solution outside the repo: never write the implementation for the students, and never change a test or an expected output to make it pass without telling them why. Tests are written before the implementation, so they fail until the students write the code; never edit a test to make it pass without telling the user.
- `THE PLAN.md`: the detailed step-by-step plan with checkboxes (not part of the submission). Tick a step only when the students say it is done; do not tick boxes or edit the plan on your own.
- `FLOWCHART.md`: architecture and flow diagrams (Mermaid), kept current (not part of the submission).
- `bin/`: build output (ignored by git, `.gitignore` has `bin/*`).

## Environment

- Develop and test in the course **dev container** (image `ghcr.io/bguspl/student-env:latest`, g++, make, valgrind, gdb), by opening the **`spl-data-center/` folder itself** in VS Code and choosing *Dev Containers: Reopen in Container*. Opening the parent `SPL/` folder gives an "add configuration files" prompt because `.devcontainer` is not at its root.
- The grader uses the Linux environment. On macOS the filesystem ignores case, so be careful that the file is named exactly `Makefile`.
- Do not install extra packages or change the dev container.
- Git: the repo was cloned from `https://github.com/bguspl/spl27-ass1-students` (`origin`, read-only for students). The first commit `Assignment 1 skeleton` is the original skeleton. To back up work, push to a **private** repo of the students' own (`git remote set-url origin <url>`).

## Known issues in the supplied skeleton (reported, not fixed)

- `include/SchedulingPolicy.h`: include guard mismatch (`#ifndef SCHEDULING_POLICY_H_` vs `#define SCHEDULING_POLICY_H`) and missing includes (`<vector>`, `Request.h`, `GPU.h`).
- `include/GPU.h` uses `Request`, `GenerativeRequest` and `EmbeddingRequest` without declaring them.
- `src/Model.cpp` calls `gpu.writeToBlock(...)` but `Model.h` only forward-declares `GPU`, so `Model.cpp` needs `#include "GPU.h"` (currently a compile error).
- `Request` has virtual functions but no virtual destructor (`-Wnon-virtual-dtor` warnings until the students add it).
- Most Rule-of-5 members and destructors are not declared yet; identifying which classes need them is part of the assignment.

## Plan the students are following (in order)

0. Setup: dev container, Makefile, header fixes.
1. `MemoryBlock`, `KVBlock`, `EmbeddingWorkspace` (raw `int*`, Rule of 5, virtual destructor, `clone()`).
2. `Request`, `GenerativeRequest`, `EmbeddingRequest` (virtual destructor, `clone(const Model&)`, reservations, `act()`).
3. `GPU` (slots, reservations, `allocateBlock`, eviction, prefix cache, `copyMemoryFromOtherGPU`, counters, Rule of 5 with deep copy via `clone()` and refcount restore).
4. Scheduling policies (ties broken by lower id; do not duplicate the prefix logic).
5. `Server` (`step`, `serve`, admission with GPU selection, Rule of 5, copy/move in the middle of a run).
6. Verification: own test configs, valgrind, `make clean && make` with zero warnings, remove debug prints, zip.

## Key ideas to keep in mind (oral exam topics)

- Who owns what: the GPU creates and deletes all blocks; requests hold only **slot indices**; the server owns GPUs, models, requests and policy; requests do not own their `Model` (non-owning reference).
- Lifetime of a block and of a request, from creation to deletion; which classes need the Rule of 5 and why; what a copy or move of the server in the middle of a run must do.
- Virtual destructors for classes deleted through base pointers; `delete[]` for `new[]`; moved-from objects must stay safe to destroy.
