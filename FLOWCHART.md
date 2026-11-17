# Architecture and flow charts

> Not part of the submission (exclude from the zip). Open with a Markdown preview that renders Mermaid (VS Code: Markdown Preview Mermaid support, or GitHub).
> **Keep this file up to date after every big architecture change** (see CLAUDE.md).
> Last updated: 2026-11-17, state = skeleton only (nothing of the assignment implemented yet).

## 1. Status of the code today

| File | State |
|---|---|
| `src/Main.cpp` | supplied, never change: `Server server(argv[1]); server.serve();` |
| `src/Server.cpp` | only `readConfig` (supplied). Constructor, `step()`, `serve()` **not written** |
| `src/Model.cpp` | `generateTokenEmbedding`, `mixByte`, `mixString` supplied. The `Model` constructor and `tokenizer` are **not written yet**. Does not compile yet (needs `#include "GPU.h"`) |
| `include/MemoryBlock.h`, `GPU.h`, `Request.h`, `SchedulingPolicy.h` | declarations only. No `.cpp` files yet, no destructors, no Rule of 5 |
| `Makefile` | work in progress |

## 2. Classes and ownership (as declared in the headers, plus what the PDF requires)

```mermaid
classDiagram
    class Server {
        -vector~GPU~ gpus
        -vector~Model*~ models
        -vector~Request*~ nonSubmittedRequests
        -vector~Request*~ waitingRequests
        -vector~Request*~ activeRequests
        -SchedulingPolicy* policy
        -readConfig(path) Config
        +step() bool
        +serve()
    }
    class GPU {
        -size_t blocksNum
        -size_t blockSize
        -vector~MemoryBlock*~ memory
        +availableSlots()
        +reserve() unreserve()
        +allocateBlock(request) size_t
        +acquire(slot) release(slot)
        +findLongestCachedPrefix()
        +copyMemoryFromOtherGPU()
        +assignPrefixToBlock()
    }
    class MemoryBlock {
        <<abstract>>
        #size_t size
        #int refCount
        #int* data
        +onLastRelease() IdleAction
        +clone() MemoryBlock*
    }
    class KVBlock
    class EmbeddingWorkspace
    class Request {
        <<abstract>>
        #int id
        #const Model& model
        #int admissionCycle
        #vector~string~ tokens
        #vector~size_t~ memoryBlocks
        #size_t reservedBlocks
        +act(gpu)
        +reserveMemory(gpu)
        +allocateOneBlock(gpu, slot)
        +clone(model) Request*
    }
    class GenerativeRequest
    class EmbeddingRequest
    class Model {
        -string modelId
        -size_t embeddingSize
        +tokenizer(text)
        +generateTokenEmbedding()
    }
    class SchedulingPolicy {
        <<abstract>>
        +choose(eligible, gpus) vector~int~
        +clone() SchedulingPolicy*
    }
    class ArrivalOrderPolicy
    class ShortestJobPolicy
    class LongestPrefixPolicy

    Server "1" *-- "*" GPU : owns by value
    Server "1" *-- "*" Model : owns (raw pointers)
    Server "1" *-- "*" Request : owns (raw pointers)
    Server "1" *-- "1" SchedulingPolicy : owns
    GPU "1" *-- "*" MemoryBlock : creates and deletes
    MemoryBlock <|-- KVBlock
    MemoryBlock <|-- EmbeddingWorkspace
    Request <|-- GenerativeRequest
    Request <|-- EmbeddingRequest
    SchedulingPolicy <|-- ArrivalOrderPolicy
    SchedulingPolicy <|-- ShortestJobPolicy
    SchedulingPolicy <|-- LongestPrefixPolicy
    Request --> Model : non-owning reference
    Request ..> GPU : holds slot indices only
    GPU ..> Request : double dispatch via allocateOneBlock
```

## 3. One server cycle (`Server::step`, from PDF section 4.1)

```mermaid
flowchart TD
    A([step called]) --> B{"Any request pending, waiting or active?"}
    B -- no --> Z([return false])
    B -- yes --> C["Move requests with admissionCycle == cycle from nonSubmitted to waiting"]
    C --> C2{"Can the request never fit?"}
    C2 -- yes --> C3["Print rejected, delete the request"]
    C2 -- no --> D
    C3 --> D["policy.choose gives the order of waiting requests"]
    D --> E["For each waiting request in that order"]
    E --> F{"Some GPU with blocks needed <= availableSlots?"}
    F -- no --> E
    F -- yes --> G["Pick the GPU: longest cached prefix, then fewest new blocks, then lowest index"]
    G --> H{"Another GPU has a longer cached prefix?"}
    H -- yes --> I["copyMemoryFromOtherGPU"]
    H -- no --> J
    I --> J["request.reserveMemory: acquire cached blocks and reserve the rest"]
    J --> K["Move request to activeRequests"]
    K --> E
    E -- done --> L["For each active request, in activation order: act"]
    L --> M{"request.finished?"}
    M -- no --> L
    M -- yes --> N["Print finished line, deallocateMemory, remove from active"]
    N --> L
    L -- done --> O["cycle++"]
    O --> P([return true])
```

## 4. Block lifecycle (PDF sections 4.2 and 4.4.3)

```mermaid
stateDiagram-v2
    [*] --> Empty
    Empty --> Active: allocateBlock, refCount 1
    Active --> Active: acquire / release, refCount above 0
    Active --> Idle: last release, KVBlock with a prefix key
    Active --> Empty: last release, no key or EmbeddingWorkspace (deleted)
    Idle --> Active: acquire (cache hit)
    Idle --> Empty: evicted by allocateBlock or copy (counts as eviction)
```
