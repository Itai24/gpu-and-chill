# `big_edge_cases.json`: one big config to compare two implementations

Not part of the submission. Run it and compare with the expected output:

```bash
./bin/server big_edge_cases.json > mine.txt && diff big_edge_cases.expected mine.txt && echo SAME
```

and under valgrind:

```bash
valgrind --leak-check=full --show-reachable=yes ./bin/server big_edge_cases.json
```

## How the expected output was checked

Two independent programs give exactly the same 26 lines:

1. this project's C++ server, and
2. a separate simulator in Python, written only from the PDF's rules. It agrees with the 30 scenarios in `tests/e2e/`,
   whose outputs were traced by hand. The embedding vectors come from a Python copy of the supplied
   `generateTokenEmbedding`, which also reproduces `configs/example1.json`.

## Setup

- `block_size` 8. Three GPUs: 40 bytes (5 slots), 64 bytes (8 slots), 20 bytes (**2** slots: 20 / 8 is rounded down).
- Four models, so the tokens per block `t = 8 / embedding_size` differ: `llama` (e = 2, t = 4), `mistral` (e = 4, t = 2),
  `big` (e = 8, t = 1) and `embed` (e = 4).
- Policy `longestPrefix`, so the order depends on what is cached at the time.

## What happens in it

Counted by the Python simulator:

| Event | Times |
|---|---|
| A request waits for memory (a cycle in which it does not fit anywhere) | 13 |
| Admitted to a GPU other than GPU 0 | 13 |
| Copy of a cached prefix to another GPU (`copyMemoryFromOtherGPU`), 4 blocks in all | 3 |
| An eviction while copying | 2 |
| Evictions to make room for a new block | 21 |
| Cache hits on an idle block / on a block that another active request still holds | 10 / 1 |
| A full block that is not cached because another block already has its key | 3 |
| A partly filled last block deleted (not an eviction) | 12 |
| An embedding workspace deleted | 8 |

The requests, by what they test:

| ids | Edge case |
|---|---|
| 6 | `big` with t = 1 needs 11 blocks: more than any GPU, so it is rejected on arrival. |
| 7 | The same prompt with fewer output tokens needs 7 blocks: it only fits on GPU 1 (8 slots). |
| 1, 2 | `The quick, brown fox!!` is not `the quick brown fox` (case matters), so 2 does not share 1's cache. |
| 1, 11 | The scripted output (5 words) is cut to `max_output_tokens` 3. |
| 1, 3, 10, 11 | Share the cached beginning of the same prompt. 10's prompt is exactly one cached block (prompt fully cached). |
| 4, 12, 13 | `hello world` twice gives the same vector; `Hello, World!` gives a different one. |
| 5, 18 | Embeddings with `embedding_size` = block size: 2 workspace blocks each. |
| 8 | No `scripted_output` and no `max_output_tokens`: the output is empty (the line ends in `: `). |
| 9, 22 | A partly filled last block (`mistral`, t = 2, 3 or 5 prompt tokens). |
| 14 | A prompt of only symbols (`!!! ---`): no prompt tokens, only output tokens; it reserves 3 blocks and uses 1. |
| 15 | `scripted_output` `""` with `max_output_tokens` 0: empty output. |
| 16, 21 | The same prompt in the same cycle, and 21 is listed **before** 16 in the file: 16 goes first (lower id). |
| 17 | Arrives later with the same prompt as 16 and 21: reuses their cached blocks. |
| 10, 20, 22 | The longest cached prefix is on another GPU, so it is copied first: 10 from GPU 0 to GPU 2, 20 from GPU 1 to GPU 0 (the prefix 19 left), 22 from GPU 2 to GPU 0 (the prefix 9 left). The copied blocks count as cache hits. |
| 23 | An embedding prompt with a tab and two spaces between the words: 3 tokens, no empty token. |
| 24, 25 | 25 shares a block that 24 still holds: a cache hit that takes no new slot. 25 finishes first. |

## Readings of the PDF this depends on

If the outputs differ, check these first, before looking for a bug:

- `cycles` in the summary is the number of cycles that were run (cycles are numbered from 0).
- A request admitted in a cycle also acts in that cycle. Memory released in a cycle can be used only from the next cycle.
- An empty output still has the space after the colon: `finished 8 cycle=5 gpu=2: `.
- A generative request whose prompt has no tokens left after the tokenizer (id 14) still generates its output.
