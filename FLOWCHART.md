# Architecture and flow charts

> Not part of the submission (exclude from the zip). Open with a Markdown preview that renders Mermaid (VS Code: Markdown Preview Mermaid support, or GitHub).
> **Keep this file up to date after every big architecture change** (see CLAUDE.md).
> Last updated: 2026-11-29, state = all phases (0 to 6) are done: implemented, verified in the course container (no warnings, valgrind clean, 226 tests) and the zip procedure checked. Bad input and misuse of `GPU` and `MemoryBlock` throw standard exceptions. Left: make the zip with your IDs and submit. Colors: green = implemented, yellow = partly, orange = still to do.

## Status and color legend (used in every diagram below)

| Color | Meaning |
|---|---|
| Green | Already implemented. Today: `Model`; `MemoryBlock`, `KVBlock`, `EmbeddingWorkspace` (47 tests); `Request`, `GenerativeRequest`, `EmbeddingRequest` (65 tests against a fake GPU before the real one existed, since deleted; now tested with the real GPU); `GPU` (53 tests); `SchedulingPolicy` and its three subclasses (31 tests); `Server` (65 tests and 30 end-to-end scenarios) with `ServerPrinter`. All valgrind clean |
| Yellow | Partly implemented. Today: nothing |
| Orange | Still to implement (the students' work) |

Mermaid cannot color single lines of a class box, so each member in the class diagram ends with a dot instead: 🟢 = the code exists (a method has a body, a field is initialized and used), 🟠 = still to do. Every member from the headers is listed, plus the Rule of 5 members (`dtor`, `copyCtor`, `copyAssign`, `moveCtor`, `moveAssign`; these are short names, `~` would break Mermaid). They are written in `MemoryBlock`, `GPU` and `Server`. The box color summarizes its members.

When a class or node is finished and tested, change its color to green (`todo` or `partial` becomes `done` in the diagram) and update the "Last updated" line.

## 1. Classes and ownership (as declared in the headers, plus what the PDF requires)

```mermaid
classDiagram
    class Server:::done {
        -int curCycle 🟢
        -vector~GPU~ gpus 🟢
        -vector~Model*~ models 🟢
        -vector~Request*~ nonSubmittedRequests 🟢
        -vector~Request*~ waitingRequests 🟢
        -vector~Request*~ activeRequests 🟢
        -vector~size_t~ activeGpus 🟢
        -SchedulingPolicy* policy 🟢
        -readConfig(path) Config 🟢
        -getPolicyByName(name) SchedulingPolicy* 🟢
        -clearMemory() 🟢
        +Server(configPath) 🟢
        +step() bool 🟢
        +serve() 🟢
        +dtor() 🟢
        +copyCtor() 🟢
        +copyAssign() 🟢
        +moveCtor() 🟢
        +moveAssign() 🟢
    }
    class ServerPrinter:::done {
        +printRejected(requestId, cycle)$ 🟢
        +printFinished(requestId, cycle, gpuIndex, output)$ 🟢
        +printSummary(cycles, cacheHits, evictions)$ 🟢
    }
    class GPU:::done {
        -size_t blocksNum 🟢
        -size_t blockSize 🟢
        -vector~MemoryBlock*~ memory 🟢
        -vector~SlotKey~ keys 🟢
        -map reservations 🟢
        -size_t reservedTotal 🟢
        -size_t evictions 🟢
        -size_t cacheHits 🟢
        -static size_t NOT_FOUND 🟢
        +GPU(blocksNum, blockSize) 🟢
        +dtor() 🟢
        +copyCtor() 🟢
        +copyAssign() 🟢
        +moveCtor() 🟢
        +moveAssign() 🟢
        +availableSlots() size_t 🟢
        +getBlocksForMemory(memory) size_t 🟢
        +getBlockSize() size_t 🟢
        +getBlocksNum() size_t 🟢
        +reserve(n, request) 🟢
        +unreserve(n, request) 🟢
        +allocateBlock(request) size_t 🟢
        +addMemoryBlock(GenerativeRequest, slot) 🟢
        +addMemoryBlock(EmbeddingRequest, slot) 🟢
        +acquire(slot) 🟢
        +release(slot) 🟢
        +copyMemoryFromOtherGPU(other, slots) 🟢
        +assignPrefixToBlock(slot, prefixTokens, modelId) 🟢
        +readFromBlock(slot, offset) int 🟢
        +writeToBlock(slot, offset, value) 🟢
        +findLongestCachedPrefix(modelId, embeddingSize, promptTokens) PrefixMatch 🟢
        +getEvictions() size_t 🟢
        +getCacheHits() size_t 🟢
        +isIdle(slot) bool 🟢
        -findSlotForNewBlock(isProtected) size_t 🟢
        -findSlotWithKey(modelId, prefix) size_t 🟢
        -checkOccupied(slot) 🟢
        -clearSlot(slot) 🟢
        -evictBlock(slot) 🟢
        -deleteBlocks() 🟢
        -copyBlocks(other) 🟢
        -leaveEmpty() 🟢
    }
    class MemoryBlock:::done {
        <<abstract>>
        #size_t size 🟢
        #int refCount 🟢
        #int* data 🟢
        +MemoryBlock(size) 🟢
        +writeToBlock(offset, value) 🟢
        +readFromBlock(offset) int 🟢
        +acquire() 🟢
        +release() IdleAction 🟢
        +getRefCount() int 🟢
        +onLastRelease() IdleAction 🟢
        +clone() MemoryBlock* 🟢
        +dtor() virtual 🟢
        +copyCtor() 🟢
        +copyAssign() 🟢
        +moveCtor() 🟢
        +moveAssign() 🟢
        -copy(other) 🟢
    }
    class KVBlock:::done {
        +KVBlock(size) 🟢
        +onLastRelease() IdleAction 🟢
        +clone() MemoryBlock* 🟢
    }
    class EmbeddingWorkspace:::done {
        +EmbeddingWorkspace(size) 🟢
        +onLastRelease() IdleAction 🟢
        +clone() MemoryBlock* 🟢
    }
    class Request:::done {
        <<abstract>>
        #int _id 🟢
        #const Model& _model 🟢
        #int _admissionCycle 🟢
        #vector~string~ _tokens 🟢
        #vector~size_t~ _memoryBlocks 🟢
        #size_t _currentReservedBlocks 🟢
        +Request(id, model, admissionCycle, prompt) 🟢
        #Request(other, model) 🟢
        +dtor() virtual 🟢
        +getNeededMemory(gpu) size_t 🟢
        +getMaxNeededMemory() size_t 🟢
        +getCacheableTokens() vector~string~ 🟢
        +allocateOneBlock(gpu, slot) 🟢
        +clone(model) Request* 🟢
        +deallocateMemory(gpu) 🟢
        +act(gpu) 🟢
        +finished() bool 🟢
        +reserveMemory(gpu) 🟢
        +getOutput() string 🟢
        +getNeedToUnreserve() size_t 🟢
        +getId() int 🟢
        +getModel() Model 🟢
        +getAdmissionCycle() int 🟢
    }
    class GenerativeRequest:::done {
        -string _scriptedOutput 🟢
        -size_t _maxOutputTokens 🟢
        -vector~string~ _scriptedTokens 🟢
        -vector~string~ _prefix 🟢
        +GenerativeRequest(id, model, cycle, prompt, scriptedOutput, maxOutputTokens) 🟢
        -GenerativeRequest(other, model) 🟢
        +getNeededMemory(gpu) size_t 🟢
        +getMaxNeededMemory() size_t 🟢
        +getCacheableTokens() vector~string~ 🟢
        +getOutput() string 🟢
        +finished() bool 🟢
        +getNeedToUnreserve() size_t 🟢
        +allocateOneBlock(gpu, slot) 🟢
        +clone(model) Request* 🟢
        +reserveMemory(gpu) 🟢
        +act(gpu) 🟢
    }
    class EmbeddingRequest:::done {
        -size_t _processed 🟢
        -vector~int~ _result 🟢
        +EmbeddingRequest(id, model, cycle, prompt) 🟢
        -EmbeddingRequest(other, model) 🟢
        +getNeededMemory(gpu) size_t 🟢
        +getMaxNeededMemory() size_t 🟢
        +getCacheableTokens() vector~string~ 🟢
        +getOutput() string 🟢
        +finished() bool 🟢
        +getNeedToUnreserve() size_t 🟢
        +allocateOneBlock(gpu, slot) 🟢
        +clone(model) Request* 🟢
        +reserveMemory(gpu) 🟢
        +act(gpu) 🟢
    }
    class Model:::done {
        -string modelId 🟢
        -size_t embeddingSize 🟢
        +Model(id, embeddingSize) 🟢
        +getId() string 🟢
        +getEmbeddingSize() size_t 🟢
        +tokenizer(text) vector~string~ 🟢
        +generateTokenEmbedding(tokens, gpu, slot, offset) 🟢
        -mixByte(state, byte) uint64 🟢
        -mixString(state, text) uint64 🟢
    }
    class SchedulingPolicy:::done {
        <<abstract>>
        +dtor() virtual default 🟢
        +choose(eligible, gpus) vector~int~ 🟢
        +clone() SchedulingPolicy* 🟢
    }
    class ArrivalOrderPolicy:::done {
        +choose(eligible, gpus) vector~int~ 🟢
        +clone() SchedulingPolicy* 🟢
    }
    class ShortestJobPolicy:::done {
        +choose(eligible, gpus) vector~int~ 🟢
        +clone() SchedulingPolicy* 🟢
    }
    class LongestPrefixPolicy:::done {
        +choose(eligible, gpus) vector~int~ 🟢
        +clone() SchedulingPolicy* 🟢
    }

    Server "1" *-- "*" GPU : owns by value
    Server "1" *-- "*" Model : owns (raw pointers)
    Server "1" *-- "*" Request : owns (raw pointers)
    Server "1" *-- "1" SchedulingPolicy : owns
    Server ..> ServerPrinter : prints through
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

    classDef done fill:#c8e6c9,stroke:#2e7d32,color:#000
    classDef partial fill:#fff3b0,stroke:#b28900,color:#000
    classDef todo fill:#ffcc99,stroke:#e65100,color:#000
```

## 2. One server cycle (`Server::step`, from PDF section 4.1)

```mermaid
flowchart TD
    S0["readConfig parses the JSON file (supplied)"] --> S1["Server constructor builds GPUs, models, requests and policy"]
    S1 --> A([step called])
    A --> B{"Any request pending, waiting or active?"}
    B -- no --> Z([return false])
    B -- yes --> C["Move requests with admissionCycle == cycle from nonSubmitted to waiting"]
    C --> C2{"Can the request never fit?"}
    C2 -- yes --> C3["Print rejected, delete the request"]
    C2 -- no --> D
    C3 --> D["policy.choose gives the order of waiting requests"]
    D --> E["For each waiting request in that order"]
    E --> F{"chooseGpu: some GPU with new blocks + idle cached blocks <= availableSlots?"}
    F -- "no, stays waiting" --> E
    F -- yes --> G["Pick the GPU: most cached blocks, then fewest slots to take, then lowest index"]
    G --> H{"Another GPU has a longer cached prefix?"}
    H -- yes --> I["copyLongerPrefix: copyMemoryFromOtherGPU"]
    H -- no --> J
    I --> J["request.reserveMemory: acquire cached blocks and reserve the rest"]
    J --> K["Move request to activeRequests, its GPU to activeGpus"]
    K --> E
    E -- done --> L["For each active request, in activation order: act"]
    L --> M{"request.finished?"}
    M -- no --> L
    M -- yes --> N["Print finished line, deallocateMemory, delete, remove from activeRequests and activeGpus"]
    N --> L
    L -- done --> O["cycle++"]
    O --> P([return true])
    Q([serve called]) --> R["Call step until it returns false"]
    R --> T["Print the summary: cycles, cache hits and evictions of all GPUs"]

    classDef done fill:#c8e6c9,stroke:#2e7d32,color:#000
    classDef partial fill:#fff3b0,stroke:#b28900,color:#000
    classDef todo fill:#ffcc99,stroke:#e65100,color:#000
    class S0,S1,A,B,Z,C,C2,C3,D,E,F,G,H,I,J,K,L,M,N,O,P,Q,R,T done
```

## 3. Block lifecycle (PDF sections 4.2 and 4.4.3)

The blocks already say what should happen on the last release (`onLastRelease`: `KeepCached` or `Destroy`). The `GPU` moves them between these states.

```mermaid
stateDiagram-v2
    [*] --> Empty
    Empty --> Active: allocateBlock, refCount 1
    Active --> Active: acquire / release, refCount above 0
    Active --> Idle: last release, KVBlock with a prefix key
    Active --> Empty: last release, no key or EmbeddingWorkspace (deleted)
    Idle --> Active: acquire (cache hit)
    Idle --> Empty: evicted by allocateBlock or copy (counts as eviction)

    classDef done fill:#c8e6c9,stroke:#2e7d32,color:#000
    class Empty,Active,Idle done
```
