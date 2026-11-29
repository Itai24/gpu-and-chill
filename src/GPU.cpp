#include <algorithm>
#include <stdexcept>
#include <utility>
#include "GPU.h"
#include "MemoryBlock.h"
#include "Request.h"

const std::size_t GPU::NOT_FOUND;   // the definition of the constant that GPU.h declares

GPU::SlotKey::SlotKey() : modelId(), prefix() {}

GPU::GPU(std::size_t blocksNum, std::size_t blockSize)
    : blocksNum(blocksNum),
      blockSize(blockSize),
      memory(blocksNum, nullptr),
      keys(blocksNum),
      reservations(),
      reservedTotal(0),
      evictions(0),
      cacheHits(0) {
    if (blockSize == 0) {
        throw std::invalid_argument("GPU: block size is 0");   // getBlocksForMemory divides by it
    }
}

// ---- Rule of 5 -------------------------------------------------------------------------------------------------

GPU::~GPU() {
    deleteBlocks();
}

GPU::GPU(const GPU& other)
    : blocksNum(other.blocksNum),
      blockSize(other.blockSize),
      memory(other.memory.size(), nullptr),
      keys(other.keys),
      reservations(other.reservations),
      reservedTotal(other.reservedTotal),
      evictions(other.evictions),
      cacheHits(other.cacheHits) {
    copyBlocks(other);
}

// The copy is built first and only then taken over: if copying throws (out of memory), *this is unchanged.
GPU& GPU::operator=(const GPU& other) {
    if (this != &other) {   // a = a needs no work
        GPU copy(other);            // may throw
        *this = std::move(copy);    // the move assignment frees the old blocks and cannot throw
    }
    return *this;
}

// A move takes over the vectors, with the pointers in them: no block is copied or deleted.
GPU::GPU(GPU&& other) noexcept
    : blocksNum(other.blocksNum),
      blockSize(other.blockSize),
      memory(std::move(other.memory)),
      keys(std::move(other.keys)),
      reservations(std::move(other.reservations)),
      reservedTotal(other.reservedTotal),
      evictions(other.evictions),
      cacheHits(other.cacheHits) {
    other.leaveEmpty();
}

GPU& GPU::operator=(GPU&& other) noexcept {
    if (this != &other) {
        deleteBlocks();   // our own blocks would leak otherwise
        blocksNum = other.blocksNum;
        blockSize = other.blockSize;
        memory = std::move(other.memory);
        keys = std::move(other.keys);
        reservations = std::move(other.reservations);
        reservedTotal = other.reservedTotal;
        evictions = other.evictions;
        cacheHits = other.cacheHits;
        other.leaveEmpty();
    }
    return *this;
}

void GPU::deleteBlocks() {
    for (MemoryBlock* block : memory) {
        delete block;   // deleting nullptr (an empty slot) does nothing
    }
}

// Used by the copy constructor: memory already has the right number of slots, all nullptr.
void GPU::copyBlocks(const GPU& other) {
    for (std::size_t i = 0; i < other.memory.size(); i++) {
        if (other.memory[i] != nullptr) {
            memory[i] = other.memory[i]->clone();   // keeps the concrete type of the block
            // a clone has reference count 0: restore it. Not GPU::acquire, which would count a cache hit.
            for (int ref = 0; ref < other.memory[i]->getRefCount(); ref++) {
                memory[i]->acquire();
            }
        }
    }
}

// No slots and nothing reserved. The pointers now belong to another GPU, so they must not be deleted here.
void GPU::leaveEmpty() {
    memory.clear();
    keys.clear();
    reservations.clear();
    blocksNum = 0;
    reservedTotal = 0;
    evictions = 0;
    cacheHits = 0;
}

// ----------------------------------------------------------------------------------------------------------------

std::size_t GPU::availableSlots() const {
    std::size_t activeBlocks = 0;
    for (MemoryBlock* memBlock : memory) {
        if (memBlock != nullptr && memBlock->getRefCount() > 0) {
            activeBlocks++;
        }
    }
    return blocksNum - activeBlocks - reservedTotal;
}

std::size_t GPU::getBlocksForMemory(std::size_t memory) const {
    return memory / blockSize + (memory % blockSize != 0);
}

std::size_t GPU::getBlockSize() const {
    return blockSize;
}

std::size_t GPU::getBlocksNum() const {
    return blocksNum;
}

void GPU::reserve(std::size_t n, const Request& request) {
    if (n > availableSlots()) {   // the unsigned count would wrap around
        throw std::logic_error("GPU: not enough available slots to reserve");
    }
    reservations[request.getId()] += n;
    reservedTotal += n;
}

void GPU::unreserve(std::size_t n, const Request& request) {
    // Never remove more than the request has reserved: the counters are unsigned and would wrap around.
    n = std::min(n, reservations[request.getId()]);
    reservations[request.getId()] -= n;
    reservedTotal -= n;
}

void GPU::checkOccupied(std::size_t slot) const {
    if (slot >= memory.size() || memory[slot] == nullptr) {
        throw std::out_of_range("GPU: slot is out of range or empty");
    }
}

// The slot becomes empty and forgets its cache key, so that a new block in it does not inherit the old key.
void GPU::clearSlot(std::size_t slot) {
    delete memory[slot];
    memory[slot] = nullptr;
    keys[slot] = SlotKey();
}

// An eviction: an idle block is thrown away to make room. Only these are counted.
void GPU::evictBlock(std::size_t slot) {
    clearSlot(slot);
    evictions++;
}

// The slot for a new block: the lowest empty slot, otherwise the idle block with the lowest slot (to be evicted),
// skipping the protected ones. Returns NOT_FOUND if there is no such slot.
std::size_t GPU::findSlotForNewBlock(const std::vector<bool>& isProtected) const {
    std::size_t openSlot = NOT_FOUND;

    for (std::size_t i = 0; i < memory.size(); i++) {
        if (memory[i] == nullptr) {
            return i;
        } else if (openSlot == NOT_FOUND && memory[i]->getRefCount() == 0 && (isProtected.empty() || !isProtected[i])) {
            openSlot = i;
        }
    }
    return openSlot;
}

std::size_t GPU::allocateBlock(const Request& request) {
    if (reservations[request.getId()] == 0) {
        throw std::logic_error("GPU: allocating a block without a reservation");
    }

    std::size_t openSlot = findSlotForNewBlock();

    if (openSlot == NOT_FOUND) {
        throw std::logic_error("GPU: no empty or idle slot");
    }
    if (memory[openSlot] != nullptr) {
        evictBlock(openSlot);   // no empty slot: this is the idle block with the lowest slot
    }
    request.allocateOneBlock(*this, openSlot);
    memory[openSlot]->acquire();

    reservations[request.getId()]--;
    reservedTotal--;
    return openSlot;
}

void GPU::addMemoryBlock(const GenerativeRequest& request, std::size_t slot) {
    if (slot >= memory.size() || memory[slot] != nullptr) {   // an old block would leak
        throw std::logic_error("GPU: slot is out of range or not empty");
    }
    memory[slot] = new KVBlock(blockSize);
}

void GPU::addMemoryBlock(const EmbeddingRequest& request, std::size_t slot) {
    if (slot >= memory.size() || memory[slot] != nullptr) {   // an old block would leak
        throw std::logic_error("GPU: slot is out of range or not empty");
    }
    memory[slot] = new EmbeddingWorkspace(blockSize);
}

void GPU::acquire(std::size_t slot) {
    checkOccupied(slot);
    memory[slot]->acquire();
    cacheHits++;
}

void GPU::release(std::size_t slot) {
    checkOccupied(slot);
    IdleAction action = memory[slot]->release();
    if (memory[slot]->getRefCount() > 0) {
        return;   // another request still holds the block
    }
    // Nobody holds it now: it is kept only if this kind of block is cached and it has a key to be found by.
    // Deleting here is not an eviction, so it is not counted.
    if (action == IdleAction::Destroy || keys[slot].prefix.empty()) {
        clearSlot(slot);
    }
}

void GPU::copyMemoryFromOtherGPU(const GPU& other, const std::vector<std::size_t>& slots) {
    for (std::size_t source : slots) {   // all checked before anything changes
        other.checkOccupied(source);
    }

    // The blocks of this chain must not be evicted to make room for each other. The ones that are already here are
    // marked before anything is copied: otherwise copying an earlier block could evict a later one.
    std::vector<bool> isProtected(memory.size(), false);
    for (std::size_t source : slots) {
        std::size_t existing = findSlotWithKey(other.keys[source].modelId, other.keys[source].prefix);
        if (existing != NOT_FOUND) {
            isProtected[existing] = true;
        }
    }

    for (std::size_t source : slots) {
        const SlotKey& sourceKey = other.keys[source];   // source is a slot number in the OTHER gpu
        if (findSlotWithKey(sourceKey.modelId, sourceKey.prefix) != NOT_FOUND) {
            continue;   // this GPU already has the block
        }
        std::size_t target = findSlotForNewBlock(isProtected);
        if (target == NOT_FOUND) {
            break;   // no room: the rest of the chain would be of no use without this block
        }
        if (memory[target] != nullptr) {
            evictBlock(target);
        }
        memory[target] = other.memory[source]->clone();   // a clone has reference count 0: the copy is idle
        keys[target] = sourceKey;
        isProtected[target] = true;
    }
}

std::size_t GPU::findSlotWithKey(const std::string& modelId, const std::vector<std::string>& prefix) const {
    for (std::size_t i = 0; i < keys.size(); i++) {
        if (keys[i].modelId == modelId && keys[i].prefix == prefix) {
            return i;
        }
    }
    return NOT_FOUND;
}

void GPU::assignPrefixToBlock(std::size_t slot, const std::vector<std::string>& prefixTokens, const std::string& modelId) {
    checkOccupied(slot);
    if (findSlotWithKey(modelId, prefixTokens) != NOT_FOUND) {
        // another block already has this key: only one copy is cached, so this block stays without a key
        return;
    }
    keys[slot].modelId = modelId;
    keys[slot].prefix = prefixTokens;
}

int GPU::readFromBlock(std::size_t slot, std::size_t offset) const {
    checkOccupied(slot);
    return memory[slot]->readFromBlock(offset);
}

void GPU::writeToBlock(std::size_t slot, std::size_t offset, int value) {
    checkOccupied(slot);
    memory[slot]->writeToBlock(offset, value);
}

// The cached blocks of the longest beginning of the prompt: the blocks whose keys are its first t, 2t, 3t, ... tokens,
// up to the first one that is missing. One pass over the slots puts every key that is a beginning of the prompt in its
// place in the chain (found[k] is the slot of the first (k+1)*t tokens), and the chain is then cut at the first gap.
PrefixMatch GPU::findLongestCachedPrefix(const std::string& modelId, std::size_t embeddingSize,
                                         const std::vector<std::string>& promptTokens) const {
    if (embeddingSize == 0 || embeddingSize > blockSize) {   // both would end in a division by 0
        throw std::invalid_argument("GPU: bad embedding size");
    }
    std::size_t tokensPerBlock = blockSize / embeddingSize;
    std::vector<std::size_t> found(promptTokens.size() / tokensPerBlock, NOT_FOUND);   // NOT_FOUND = missing

    for (std::size_t i = 0; i < keys.size(); i++) {
        const SlotKey& keySlot = keys[i];
        std::size_t length = keySlot.prefix.size();
        // The cheap checks come first. The length must be checked before std::equal, which would otherwise read past
        // the end of the prompt.
        if (keySlot.modelId == modelId && length > 0 && length <= promptTokens.size() && length % tokensPerBlock == 0 &&
            std::equal(keySlot.prefix.begin(), keySlot.prefix.end(), promptTokens.begin())) {
            found[length / tokensPerBlock - 1] = i;
        }
    }

    std::size_t chain = 0;
    while (chain < found.size() && found[chain] != NOT_FOUND) {
        chain++;
    }
    found.resize(chain);   // a block after a gap is of no use
    return PrefixMatch{chain * tokensPerBlock, std::move(found)};
}

std::size_t GPU::getEvictions() const {
    return evictions;
}

std::size_t GPU::getCacheHits() const {
    return cacheHits;
}

bool GPU::isIdle(std::size_t slot) const {
    if (slot >= memory.size()) {
        throw std::out_of_range("GPU: slot is out of range");
    }
    return memory[slot] != nullptr && memory[slot]->getRefCount() == 0;   // an empty slot is not idle
}
