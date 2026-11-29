# End-to-end scenarios

Every `NAME.json` is a configuration, and `NAME.expected` is exactly what `bin/server NAME.json` must print.
They are used twice: by `tests/test_server.cpp` (in the same process) and by `tests/run_e2e.sh` (on the real program,
also under valgrind). Run them with `make -C tests server` and `make -C tests e2e`.

**The expected outputs were worked out by hand from the PDF, cycle by cycle.** They are not produced by any
program. If you think one is wrong, trace it by hand, and check the assumptions below with the staff.

## Common setup

`block_size` is 4 and the model has `embedding_size` 2 (unless a scenario says otherwise), so a block holds
`t = 2` tokens, and a GPU with `memory_bytes` bytes has `memory_bytes / 4` slots. A generative request with `n`
prompt tokens and a cap of `m` needs `ceil((n + m) / 2)` blocks, and computes one token per cycle.

## Assumptions the PDF does not state in words

- Cycles are numbered from 0.
- `cycle=<c>` in a `finished` line is the cycle in which the last `act()` ran. In a `rejected` line it is the
  arrival cycle.
- Within a cycle the lines come in this order: rejections (arrival), then finished requests in activation order.
- `cycles=<n>` is the number of cycles that were run: the last event happened in cycle `n - 1`. Cycles before the
  first arrival are run too (they are empty).
- A request admitted in a cycle also acts in that cycle. Memory released in a cycle is available in the next one.

## The scenarios

| Scenario | What it checks |
|---|---|
| `01_single_generative` | one request, 5 tokens: cycles 0 to 4, no cache, no eviction |
| `02_rejected_and_late_arrival` | a request that needs 4 blocks on a 2-slot GPU is rejected on arrival and does not block the next one |
| `03_idle_cycles_before_the_first_arrival` | the only request arrives in cycle 3: cycles 0 to 2 run empty and count |
| `04_cache_hit_on_prompt_and_output_blocks` | the 2nd request reuses 2 cached blocks, one of them holds an **output** token (`c x`): 2 cache hits, 2 cycles instead of 5 |
| `05_eviction_of_idle_cached_blocks` | a request needs all 3 slots: it takes the empty slot, then evicts the idle blocks with the lowest slots (2 evictions) |
| `06_waiting_until_memory_is_released` | 2 requests of 2 blocks on a 3-slot GPU: the second waits until the first is done, then evicts one idle block |
| `07_a_request_that_does_not_fit_is_skipped` | request 2 does not fit but request 3 (later in the order) does: the server keeps examining the waiting requests |
| `08_shortest_job_goes_first` | `shortestJob`: the 1-block request runs first, the 2-block request waits |
| `09_arrival_order_goes_first` | the same configuration in `arrivalOrder`: the opposite order |
| `10_longest_prefix_goes_first` | `longestPrefix`: the request with 2 cached blocks is admitted first (its 2 blocks are acquired: 2 hits), the other waits |
| `11_the_same_requests_in_arrival_order` | the same requests in `arrivalOrder`: a different order of the `finished` lines |
| `12_two_gpus` | two requests, two GPUs: the first goes to GPU 0, the second does not fit there and goes to GPU 1 |
| `13_copy_of_a_cached_prefix_to_another_gpu` | GPU 0 has the longest cached prefix but no room: the request goes to GPU 1, and the 2 cached blocks are **copied** there (2 hits, no recomputation) |
| `14_two_models_do_not_share_a_cache` | the same prompt on two models: no cache hit |
| `15_the_same_prefix_computed_at_the_same_time_is_cached_once` | two requests compute the same prefix in the same cycles: only one set of blocks gets keys, the others are deleted (so no eviction later) |
| `16_no_requests` | nothing to do: only the summary, `cycles=0` |
| `17_the_gpu_with_the_most_cached_blocks_wins` | GPU choice rule 1: the GPU with the most cached blocks of the prefix wins, even though GPU 0 has room |
| `18_with_equal_cache_the_gpu_that_needs_fewer_blocks_wins` | GPU choice rule 2: equal cached prefix on both GPUs, but on GPU 1 the cached blocks are shared with an active request, so it needs fewer new slots |
| `19_evictions_on_a_gpu_other_than_the_first_are_counted` | the evictions happen on GPU 1 while GPU 0 is busy: the summary adds up the evictions of **every** GPU |
| `20_output_cut_to_max_and_shorter_than_max` | a scripted output longer than `max_output_tokens` is cut (`x y z w`, max 2 → `x y`); a shorter one ends early and gives back its unused reservation |
| `21_no_output_tokens` | no `scripted_output` / `max_output_tokens` 0: only the prompt is computed, the output is empty (the line ends in `: `) |
| `22_tokenizer_punctuation_and_case` | `--` and `...` disappear, `there's` → `theres`; `Hello, WORLD` hits the cache of `Hello WORLD`, but `hello world` does not (case matters): 1 hit |
| `23_exact_fit_and_slots_rounded_down` | 14 bytes / block 4 = 3 slots; a 3-block request fits exactly on GPU 1 (not rejected), a 4-block one is rejected |
| `24_embedding_shapes_and_mean` | `embedding_size` = block size (2 blocks) and < block size (1 block); `cat cat!` gives the same mean as `cat`; models give different vectors |
| `25_embedding_rejected_and_waiting` | an embedding that needs 2 blocks on a 1-slot GPU is rejected even with a short prompt; another waits for the slot and evicts the idle KV block |
| `26_same_cycle_finish_in_activation_order` | `shortestJob` admits 5 before 1; both finish in cycle 4, and the lines follow activation order, not the id |
| `27_arrival_ties_by_id_not_file_order` | id 7 is listed before id 3 with the same cycle: 3 goes first; 7 (cycle 0) still goes before 5 (cycle 1) |
| `28_fully_cached_prompt_with_no_work_left` | the whole prompt is cached and there is no output: 2 hits, and the request finishes in the cycle it is admitted |
| `29_partial_last_block_is_deleted_not_evicted` | the half-full last block is deleted when its request ends, so the next request finds an empty slot: only 1 eviction |
| `30_cached_chain_stops_at_a_gap` | `a b` was evicted but `a b c d` is still cached: the chain stops at the gap, so 0 hits |
| `31_embedding_workspace_is_allocated_on_admission` | no empty slot; embedding 10 is admitted before 11 in the same cycle and creates its workspace **on admission** (PDF 4.4.5: `reserveMemory` "reserves and allocates"), evicting `a b`; so 11 finds no cached prefix and computes all 3 tokens |

## A trace, to show how they were derived: `10_longest_prefix_goes_first`

`longestPrefix`, one GPU with 4 slots, `t = 2`.

- Request 1 (cycle 0): prompt `a b c d`, output `e`, cap 1: 5 tokens, so blocks `[a b]` (key `a b`), `[c d]` (key `a b c d`)
  and `[e]` (no key, deleted at the end). It runs in cycles 0 to 4: `finished 1 cycle=4`. Slots 0 and 1 stay idle and cached,
  slots 2 and 3 are empty.
- Cycle 5: requests 2 (`w x` / `y z`, 2 blocks) and 3 (`a b c d` / `q r`) arrive. Request 3 has `h = 4` (two cached blocks),
  request 2 has `h = 0`, so the order is 3, 2. Request 3 needs 1 new block and 2 idle ones: 3 slots, it fits (4 available) and
  acquires slots 0 and 1: **2 cache hits**. 1 slot is left, request 2 needs 2: it waits.
- Request 3 computes `q` (new block in the lowest empty slot 2) and `r` (the block is full, it gets a key): `finished 3 cycle=6`.
- Cycle 7: request 2 is admitted (all 4 slots are available). Its first block goes to the empty slot 3. Its second block needs a
  slot and there is none empty, so it **evicts the lowest idle block, slot 0**: 1 eviction. `finished 2 cycle=10`.
- The summary: `cycles=11` (cycles 0 to 10), `cache_hits=2`, `evictions=1`.
