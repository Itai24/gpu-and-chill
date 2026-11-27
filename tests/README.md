# Tests

Not part of the submission. Tests are written **before** the code they test (TDD): a test fails until you implement
the thing it checks. Run them inside the dev container (it has `g++` 13 and `valgrind`).

| Command | Tests | What it covers |
|---|---|---|
| `make -C tests memory_block` | 47 | `MemoryBlock`, `KVBlock`, `EmbeddingWorkspace`: Rule of 5, clone, reference counts |
| `make -C tests request` | 65 | `Request`, `GenerativeRequest`, `EmbeddingRequest`, against a **fake GPU** (retired once `GPU.h` declares a destructor) |
| `make -C tests gpu` | 53 | `GPU`: slots, reservations, allocation, eviction, the prefix cache, copying memory between GPUs, copy/move |
| `make -C tests policy` | 31 | the three scheduling policies, the example of the PDF, a comparison with a simple sort on random sets |
| `make -C tests server` | 65 | `Server`: `step`/`serve`, the 19 scenarios, copy and move at every step, random simulations with invariants |
| `make -C tests e2e` | 19 | the real `bin/server` on `tests/e2e/*.json`, output compared with `*.expected` |
| `make -C tests all_tests` | | everything above |
| `make -C tests valgrind_<name>` | | the same under valgrind: no leak, no invalid read or write (`valgrind_all` for everything) |

**Status on 27/11/2026:** `memory_block` (47/47) and `request` (65/65) pass, also under valgrind. `gpu`, `policy`, `server` and `e2e` fail because `GPU` is only a skeleton and the policies and `Server` are not written yet.

## Reading a failure

- `No rule to make target bin/X.o`: the source file `src/X.cpp` or its rule in the root `Makefile` does not exist yet.
- `cannot declare variable ... to be of abstract type`: a class still has pure virtual functions without an override
  (the three policy classes today).
- `CHECK failed` / `CHECK_EQ failed`: a test prints the file and line, and what it expected.
- A crash (segmentation fault): the last `[ RUN  ]` line says which test it was.
- For the server tests, an output that differs from the expected one is a good time to trace the scenario by hand
  (`tests/e2e/README.md` explains how the expected outputs were derived, and what is assumed).

## How the tests are built

- `mini_test.h` is a tiny runner (`TEST`, `CHECK`, `CHECK_EQ`, `CASE_CHECK`); no framework is allowed.
- `test_gpu.cpp`, `test_policy.cpp` and `test_server.cpp` use only the **public** functions that are declared in the
  skeleton headers, so they do not force a private design on you. The cache hits and the evictions of the summary line are
  checked through the output of the program, not through getters.
- The unit tests link against the object files that the root `Makefile` builds in `bin/` (never `Main.o`).
- The expected outputs of the scenarios were worked out by hand from the PDF. If your program disagrees with one, trace the
  scenario before you change anything, and ask the staff about the assumptions listed in `tests/e2e/README.md`.
