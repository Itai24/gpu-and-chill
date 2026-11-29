# Step-by-step plan

> Not part of the submission (exclude from the zip). Tick the boxes as you go (`- [x]`).
> Source of every rule below: the assignment PDF (section numbers in brackets). When this file and the PDF disagree, the PDF wins.
> Work test-first: write or run the tests for a step, watch them fail, implement, watch them pass, then run valgrind.
> Update `FLOWCHART.md` after every big architecture change (see CLAUDE.md).

## How to work on each step

1. Read the PDF section for it.
2. Run the matching test (`make -C tests <name>`). It should fail first. The names are `memory_block`, `gpu`, `policy`, `server` and `e2e` (the real program on `tests/e2e`); `all_tests` runs everything, and `valgrind_<name>` runs one under valgrind inside the container.
3. Write the code. Compile with the exact flags: no warnings.
4. Run the test under valgrind (inside the dev container). No leaks, no invalid reads or writes.
5. Be able to explain, in your own words, every line and every "Keep in mind" question for the step.
6. Tick the box, color it green in `FLOWCHART.md`, commit.

### Keep the Makefile in step

- **Every new `.cpp` in `src/` needs three changes:** a compile rule (`bin/X.o: src/X.cpp`), `bin/X.o` added to the link rule, and, if you wrote a test for it, a rule in `tests/Makefile` that links the objects the test needs. A forgotten file shows up as an "undefined reference" at link time.
- **Do not add new folders.** The submission may contain only `bin/`, `include/` (`*.h` and `json.hpp`), `src/` (`*.cpp`), `Makefile` and an optional `README.md`. Sources go directly in `src/` and headers directly in `include/`. If you ever do add a folder, the Makefile rules and the include paths (`-Iinclude`) must be changed to match, and the zip must still follow that structure.
- Every compile rule depends on `$(HEADERS)` (all of `include/*.h`), so editing a header rebuilds the objects. Write new rules the same way: `bin/X.o: src/X.cpp $(HEADERS)`.

### Two things that will bite you

- **`-Weffc++` warnings count as failures.** It warns when a member is not set in the constructor's initializer list, and when a class with pointer members lacks a copy constructor or copy assignment operator. Initialize every member in the initializer list, and implement the Rule of 5 where you own memory.
- **The GPU and the requests call each other.** `GPU::allocateBlock` calls `request.allocateOneBlock`, and the requests call `gpu.allocateBlock`, `acquire`, `writeToBlock`, and so on. All three (blocks, requests, GPU) are written now.

---

## Phase 0: Setup

- [x] Dev container opens on `spl-data-center/`.
- [x] Repo on GitHub (private), branch `dev`.
- [x] **Makefile: first version works.** One rule per `.cpp` that exists now; each rule's `.o` also goes in the link rule. Exact flags `-Wall -Weffc++ -std=c++11 -c -Iinclude`, only `-g` may be added. `make clean` empties `bin/` but keeps it. **The Makefile is never "finished" until the end:** it changes every time you add a source file (see "Keep the Makefile in step" above), and it is checked one last time in Phase 6.
- [x] **Fix the skeleton headers** (these were compile errors or warnings in the skeleton):
  - `SchedulingPolicy.h`: the guard is `#ifndef SCHEDULING_POLICY_H_` but `#define SCHEDULING_POLICY_H`. It needs `<vector>`, `Request.h` and `GPU.h`.
  - `GPU.h`: it uses `Request`, `GenerativeRequest` and `EmbeddingRequest` without declaring them.
  - `Model.cpp`: it needs `#include "GPU.h"` (it calls `gpu.writeToBlock`).
  - `Request.h`: virtual functions without a virtual destructor (done in step 2.1).
- [x] **`Model` constructor and `tokenizer`** [4.4.2]. Do not touch `generateTokenEmbedding`, `mixByte`, `mixString`.
  - Constructor stores the id and the embedding size.
  - `tokenizer` splits by spaces and removes every character that isn't a digit or an English letter.
  - Think about: what is the token for a word made only of punctuation? Check what the PDF and the supplied code imply.
- [x] Read `src/Server.cpp` `readConfig` and `src/Main.cpp` once, so you know what arrives in `Config`.

## Phase 1: Memory blocks [4.4.4]

Files: `include/MemoryBlock.h`, `src/MemoryBlock.cpp`. Tests: `tests/test_memory_block.cpp`. **Done** by the partner (commit `3af1142`, branch `memory-block`, merged into `dev`): 47 of 47 tests pass, valgrind is clean, no compiler warnings.

- [x] **1.1 `MemoryBlock` basics.** Constructor allocates `size` ints, all 0, `refCount` 0. `readFromBlock`, `writeToBlock`, `acquire`, `release` (returns the action from `onLastRelease()`).
- [x] **1.2 Rule of 5 for `MemoryBlock`.** It owns `int* data`.
  - Virtual destructor, `delete[] data`.
  - Copy constructor and copy assignment: own copy of the data, `refCount` 0. Assignment: self-assignment safe, no leak when the sizes differ.
  - Move constructor and move assignment: steal the pointer, leave the source with `data == nullptr` so its destructor is safe.
  - Questions you must answer: why virtual? why `delete[]`? what is a moved-from object allowed to do?
- [x] **1.3 `KVBlock` and `EmbeddingWorkspace`.** `onLastRelease()` returns `KeepCached` and `Destroy`. `clone()` returns a `new` copy of the same concrete type.
- [x] **Makefile:** add the rule for `bin/MemoryBlock.o` and put it in the link rule. Run the tests, then valgrind.

## Phase 2: Requests [4.4.5]

Files: `include/Request.h`, `src/Request.cpp` (and optionally `GenerativeRequest.cpp`, `EmbeddingRequest.cpp`). Tests: `tests/test_request.cpp` (written). **Done**: 65 of 65 tests passed against a fake GPU, also under valgrind. (`test_request.cpp` was deleted on 29/11/2026: it could not run once the real GPU existed.)

Formulas (n = prompt tokens, m = `maxOutputTokens`, e = embedding size, B = block size, t = B/e tokens per block):

| Value | Generative | Embedding |
|---|---|---|
| blocks held at the end | `ceil((n+m)/t)` | `ceil(2e/B)` |
| `getMaxNeededMemory()` | `e*(n+m)` | `2e` |
| `getNeededMemory(gpu)` | `e*(n-h+m)`, h = prompt tokens in the cached prefix on that GPU | `2e` |
| `getCacheableTokens()` | the prompt tokens | nothing |

- [x] **2.1 `Request` base.** Constructor (tokenizes the prompt with the model), the getters, virtual destructor. `model` is a non-owning reference. (Done, tested through the concrete classes.)
  - Questions: does `Request` need the Rule of 5? what happens to a `const Model&` member in a copy? why is there no copy assignment?
- [x] **2.2 `deallocateMemory(gpu)`.** Un-reserve `getNeedToUnreserve()` blocks (only when above 0), then release every slot in `memoryBlocks`, and clear the request's own state. Tested against the fake GPU; the real GPU comes in Phase 3.
- [x] **2.3 `GenerativeRequest`.** (Done. Checked against a fake GPU; the real GPU comes in Phase 3.)
  - `reserveMemory`: acquire the blocks of the cached prefix, reserve the blocks still needed.
  - `act`: one unit of work. Prefill computes the KV vector of one prompt token, decode one output token. Uses `model.generateTokenEmbedding(tokens up to and including the current one, gpu, slot, offset)`.
  - When a block becomes full, give it its prefix key with `gpu.assignPrefixToBlock`.
  - A new block when needed: `gpu.allocateBlock(*this)`, which calls back `allocateOneBlock` (double dispatch).
  - `finished`, `getOutput` (scripted tokens joined by single spaces, cut to `maxOutputTokens`), `getNeedToUnreserve`, `clone(model)`.
- [x] **2.4 `EmbeddingRequest`.** Same functions: running sum plus the current token's vector, mean with integer division, output `[v1, v2, ...]`. Its blocks are `EmbeddingWorkspace` and are never shared. (Done. Checked against a fake GPU with real memory, for `t = 1`, 2 and 4, with negative sums and a copy in the middle of a run.)
- [x] Design decisions. **Decided:** `_currentReservedBlocks` means "reserved and not used yet", is set in `reserveMemory` and goes down when a block is created (`allocateOneBlock` is `const`): in `act()` for a generative request, and in `reserveMemory` itself for an embedding request, which creates its whole workspace on admission (PDF 4.4.5: it "reserves and allocates its workspace"). A generative request keeps `_prefix` (the tokens processed so far, its size is the position) and `_scriptedTokens` (the scripted output tokenized with `model.tokenizer` and cut to `maxOutputTokens`). An embedding request keeps its running sum **inside the workspace blocks** (the sum at flat positions `0 .. e-1`, the current token's vector at `e .. 2e-1`), plus `_processed` and `_result` (the mean, saved on the last `act()`); an empty prompt prints `embeddingSize` zeros. Data members of the request classes start with an underscore, and `clone` uses a private constructor that copies everything except the model.
- [x] **`Model` getters** `getId()` and `getEmbeddingSize()` (needed from 2.3 on; the only change to `Model`).
- [x] **Makefile:** the root Makefile has rules and link entries for `Request.cpp`, `GenerativeRequest.cpp` and `EmbeddingRequest.cpp`, and `tests/Makefile` has the `request` and `valgrind_request` rules.
- [x] **`tests/test_request.cpp`.** 65 tests against a fake GPU that checks the PDF rules (run `make -C tests request`, or `valgrind_request` in the container). Checked by planting 13 bugs in a copy of the code: all were caught. This test is retired once `GPU.h` declares a destructor (the fake cannot link with it): `make -C tests request` then only prints a message.

## Phase 3: GPU [4.4.3, 4.2]

Files: `include/GPU.h`, `src/GPU.cpp`. **Done**: `tests/test_gpu.cpp`, 53 of 53 tests pass, also under valgrind. Run: `make -C tests gpu`, and `valgrind_gpu` in the container. They use only the public functions of `GPU.h`, so the private design is yours. Two things they require that the skeleton does not show: the GPU must keep reservations so that a **clone** of a request finds them (the server copies the GPU and then clones the requests), and it must restore the reference counts of the blocks when it is copied.

**Design chosen (be ready to explain it):** `memory` is a `vector<MemoryBlock*>` with one entry per slot (`nullptr` = empty). `keys` is a parallel vector of `SlotKey` (model id and prefix; an empty prefix = no key). Reservations are a `map` from request id to the number of blocks, plus their sum `reservedTotal`. `NOT_FOUND` is a private `static const` that is never a real slot number.

- [x] **3.1 Slots and counters.** Constructor (empty slots, no reservations), `availableSlots() = blocksNum - active blocks - reserved`, `getBlocksForMemory` (round up), `reserve`/`unreserve` (per request and in total), `readFromBlock`/`writeToBlock` (by slot).
- [x] `getBlockSize()`: returns `blockSize`. The requests call it to compute the tokens per block.
- [x] Where `cache_hits` is counted: in `GPU::acquire`, which the requests call only for the cached blocks at admission. `allocateBlock` and the GPU's copy call `acquire` on the block itself, so they are not counted.
- [x] **3.2 `allocateBlock(request)`.** Lowest empty slot; if none, evict the idle block with the lowest slot index (count an eviction). It works only if the request still has a reservation (otherwise it returns `NOT_FOUND`) and consumes one reserved block. The new block has no key and the GPU gives it to the request with reference count 1. Dispatch through `request.allocateOneBlock(*this, slot)`, which calls `addMemoryBlock` (two overloads).
- [x] **3.3 `acquire` and `release`.** On the last release ask the block: `KeepCached` leaves an idle block, unless it has no prefix key, then it is deleted. `Destroy` deletes it and empties the slot.
- [x] **3.4 Prefix cache.** `assignPrefixToBlock(slot, prefixTokens, modelId)`; if the same model and key already exist in another block, the block stays without a key. `findLongestCachedPrefix` returns the chain of slots for keys of the first `t, 2t, 3t, ...` prompt tokens, up to the first missing one, and the number of matched tokens. It goes over the slots once and puts every key that is a beginning of the prompt in its place in the chain, then cuts the chain at the first gap.
- [x] **3.5 `copyMemoryFromOtherGPU(other, slots)`.** Copy the cached blocks with their keys. Skip a block whose key this GPU already has. Place copies like new blocks (empty slot first, else evict the lowest idle block), but never evict a block of the chain being copied. Copies are idle; the request then acquires them as cache hits.
- [x] **3.6 Counters.** Cache hits (cached blocks acquired at admission, including copied ones) and evictions (idle blocks deleted to make room). The server reads them with `getEvictions()` and `getCacheHits()`; `isIdle(slot)` tells it whether a slot holds a block that nobody holds.
- [x] **3.7 Rule of 5 for `GPU`.** It owns `MemoryBlock*` in `memory`.
  - Destructor deletes every block.
  - Copy: clone every block with `clone()` (keeps the concrete type), copy the per-slot model id and key, reservations and counters, and **restore the reference counts** (a clone starts at 0).
  - Copy assignment: build a copy first, then move it into `*this`, so a failed copy leaves `*this` unchanged.
  - Move (`noexcept`): steal the vectors; the moved-from GPU is left empty and safe to destroy.
  - Questions: why `clone()` instead of `new KVBlock(*block)`? why do the reference counts need restoring?
- [x] **Makefile:** `GPU.cpp` has a rule and a link entry in the root Makefile. `GPU.h` declares a destructor, so `make -C tests request` says that the fake-GPU test of the requests is retired: from now on the requests are tested with the real GPU by the gpu, server and e2e tests.
- [x] `unreserve` never removes more than the request has reserved (the counters are unsigned).

## Phase 4: Scheduling policies [4.4.6]

Files: `include/SchedulingPolicy.h`, `src/SchedulingPolicy.cpp`. **Done**: `tests/test_policy.cpp`, 31 of 31 tests pass, also under valgrind. They include the example on the printed pages 14 to 15 and a comparison with a simple sort on 150 random sets of requests. Run: `make -C tests policy`.

**Design chosen (be ready to explain it):** each policy gives every request a score, and one helper, `sortOrder` (in an unnamed namespace in `SchedulingPolicy.cpp`), sorts the indices of `eligible` by the score and then by id, using `std::sort` with a lambda. The scores are the admission cycle, the number of blocks, and the longest cached prefix in tokens over all GPUs. The policies have no fields, so `clone()` is just `new ...Policy(*this)`.

- [x] **4.1 `ArrivalOrderPolicy`:** lower `admissionCycle` first.
- [x] **4.2 `ShortestJobPolicy`:** fewer `getBlocksForMemory(getMaxNeededMemory())` first.
- [x] **4.3 `LongestPrefixPolicy`:** larger cached prefix `h` on any GPU right now first; 0 for embedding requests.
- [x] All three: ties by the lower `id`; return indices into `eligible` as a permutation; do not change the requests or the GPUs; implement `clone()`.
- [x] Share the prefix-matching logic with admission instead of writing it twice. (`LongestPrefixPolicy` and the server's admission, `chooseGpu` and `copyLongerPrefix`, all use `GPU::findLongestCachedPrefix`.)
- [x] **Makefile:** a rule and a link entry for `SchedulingPolicy.cpp` in the root Makefile (`tests/Makefile` already has the `policy` rule).

## Phase 5: Server [4.4.1, 4.1, 4.3]

Files: `include/Server.h`, `src/Server.cpp` (`readConfig` is supplied), `include/ServerPrinter.h`, `src/ServerPrinter.cpp` (the output lines). **Done**: 65 of 65 server tests and every end-to-end scenario pass, also under valgrind. Tests: `tests/test_server.cpp` (65 tests: scenarios, copy and move at every step, random simulations) and 19 end-to-end scenarios in `tests/e2e/` that run on the real `bin/server`. Run: `make -C tests server`, `make -C tests e2e`, and the `valgrind_` versions in the container. Read `tests/e2e/README.md` first: it lists the assumptions about the output that the PDF does not state in words.

The `GPU` already has what the server needs from it: `getEvictions()` and `getCacheHits()` (the summary sums them over the GPUs) and `isIdle(slot)` (admission counts the idle blocks of a cached prefix).

- [x] **5.1 Constructor.** Build from `Config`: GPUs (`memoryBytes / blockSize` slots each), models, requests (create the right type per `RequestType`), the policy from its name (`arrivalOrder`, `shortestJob`, `longestPrefix`). Everything starts in `nonSubmittedRequests`.
- [x] **5.2 Destructor.** Delete the policy, the models and every request in the three vectors.
- [x] **5.3 `step()`.** Return `false` and do nothing if no request is pending, waiting or active. Otherwise one cycle, in this order:
  1. Requests with `admissionCycle == cycle` arrive. One that can never fit (`getBlocksForMemory(getMaxNeededMemory())` above `blocksNum`, the same on every GPU) is rejected on arrival: print `rejected <id> cycle=<c>`, delete it, and it never enters `waitingRequests`. The others move to `waitingRequests`.
  2. The policy orders the waiting requests.
  3. For each, in that order: find the GPUs where `getBlocksForMemory(getNeededMemory(gpu))` plus the idle blocks of its cached prefix is at most `availableSlots()`. Choose the GPU with the most cached prefix blocks, then the fewest blocks needed, then the lowest index. If another GPU has a longer cached prefix of the same model, copy it first (longest wins, lowest index on ties). Then `reserveMemory`, move it to `activeRequests`. A request that does not fit stays waiting; keep examining the next ones.
  4. Call `act()` once for every active request, in activation order (requests admitted in this cycle included). A finished one prints `finished <id> cycle=<c> gpu=<g>: <output>`, releases its memory, and leaves `activeRequests`. Memory released here is available for admission only in the **next** cycle.
  5. Advance the cycle.
- [x] **5.4 `serve()`.** Loop on `step()`, then print `summary: cycles=<n> cache_hits=<h> evictions=<e>`.
- [x] **5.5 Rule of 5 for `Server`.**
  - The skeleton has nowhere to store which GPU each active request runs on, so you need a new private field for it (for example in the server). Both `act()` and the `finished` line need it, and so does the copy.
  - Copy: deep. Copy the GPUs with their blocks, the models, the cycle and the GPU index of each active request, clone the policy, clone every request with `clone(const Model&)` using the **copy's** model with the same id. The copy and the original must then run independently and print the same output, even when copied in the middle of a run.
  - Move: steal everything; the moved-from server has no GPUs, models, requests or policy, cycle 0, is safe to destroy, and `serve()` on it prints only `summary: cycles=0 cache_hits=0 evictions=0`.
  - Questions: who owns each object? what exactly is shared between a server and its copy?
- [x] Decide (read the PDF and the forum): how the `cycles` number in the summary is counted. **Decided:** the number of cycles that were run (the last event is in cycle `cycles - 1`); a moved-from server and a run with no requests print `cycles=0`.
- [x] **Makefile:** `Server.cpp` and `Model.cpp` already have rules, and `tests/Makefile` has the `server` and `e2e` rules.

## Phase 6: Verification and submission

**Verified on 29/11/2026** in the course image (`ghcr.io/bguspl/student-env`, g++ 13.3). Only the zip with your real IDs and the Moodle submission are left, and only you can do them.

- [x] **Final Makefile check:** every `.cpp` in `src/` has a compile rule and is in the link rule, nothing else is compiled, the flags are exactly as required, and `make clean && make` works from scratch (including from a fresh clone, where `bin/` must exist). All 10 sources are there. Git cannot store an empty folder, so a fresh clone needs `mkdir -p bin` first; the zip includes the empty `bin/`.
- [x] Own configs that you can trace by hand: one per policy, rejection, eviction, a prefix copy between GPUs, embedding and generative together. These are the 30 hand-traced scenarios in `tests/e2e/` (19 first, plus 11 edge cases, 20 to 30: output cut, empty output, tokenizer, exact fit, embedding shapes, finish order, ties, a fully cached prompt, the partial last block, a gap in the cache chain), and `configs/example1.json`.
- [x] Tests that copy and move a `Server` in the middle of a run (call `step()` directly) and compare the output of the copy with the original. (In `tests/test_server.cpp`; they pass, also under valgrind.)
- [x] `valgrind --leak-check=full --show-reachable=yes ./bin/server <config>` on every config: `All heap blocks were freed` and `ERROR SUMMARY: 0 errors`. (`make -C tests valgrind_all`: 226 tests, all clean.)
- [x] `make clean && make`: no warnings, no errors, in the dev container.
- [x] No debug prints (or only inside `#ifdef DEBUG`). Output has only the lines the PDF defines. (All output goes through `ServerPrinter`; `Main.cpp` prints only its usage message, to `cerr`.)
- [x] `src/Main.cpp`, `include/json.hpp` and the supplied functions are unchanged (`git diff` against the skeleton commit `eff8af7`). Also `readConfig`, `generateTokenEmbedding`, `mixByte`, `mixString` and `.devcontainer/`. `Server.h` includes `Request.h` and `GPU.h` again, as in the skeleton.
- [ ] Zip as `ID1_ID2.zip` (run the command in `README.md` on the `submission` branch, with your IDs). **The procedure is checked:** a test zip held exactly the files below, built from scratch with 0 warnings, ran clean under valgrind, and `make clean` left `bin/` empty. It should contain only `bin/` (empty), `include/` (`*.h` and `json.hpp`), `src/`, `Makefile`, optional `README.md`. **Leave out** `CLAUDE.md`, `FLOWCHART.md`, `THE PLAN.md`, `tests/`, `configs/`, `.git`, `.gitignore`, `.devcontainer`. Run `make clean` first.
- [ ] Submit on Moodle before **26/11/2026** (only in pairs, no email).

## Oral exam preparation [5.1]

Both partners must be able to do all of this on their own:

- [ ] Explain who owns each object and why (GPU owns blocks, server owns GPUs/models/requests/policy, requests hold slot indices, requests don't own models).
- [ ] Trace the lifetime of a block and of a request, from creation to deletion.
- [ ] Say which classes need the Rule of 5, show the implementations, and say what happens in a copy or a move of the server in the middle of a run.
- [ ] Answer every "Keep in mind" box in the PDF (the printed page numbers 10, 11, 13 and 15) and general memory management questions from the course.
- [ ] Find and fix a simple bug in your own code: practice by reading each file once without looking at the tests.

## Open questions to settle

- How is `cycles` counted in the summary line? (PDF 4.3) **Decided:** the number of cycles that were run (see `tests/e2e/README.md`). The PDF has no full example, so confirm on the forum if you can.
- Which classes really need the Rule of 5? **Settled:** `MemoryBlock`, `GPU` and `Server` own resources and have it; the requests and the policies own nothing and do not need it.

## Choices already made (be ready to explain them, and check them with the staff if unsure)

- The tokenizer drops a word that becomes empty after removing symbols, and also splits on tabs and newlines.
- `MemoryBlock::release()` returns `onLastRelease()` every time; the GPU must act on it only when the count reaches 0.
- A request with an empty prompt: an embedding request prints `embeddingSize` zeros.
- `GPU::allocateBlock` for a request without a reservation throws `std::logic_error` (and so does finding no empty or idle slot, which the reservation rules make impossible).
- `GPU::unreserve` of more than was reserved removes only what was reserved.
- The GPU checks slot numbers (`std::out_of_range` for a slot that is out of range or empty) and `MemoryBlock` checks offsets. Bad configuration input throws `std::invalid_argument`.
