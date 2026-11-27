#include "GPU.h"
#include "MemoryBlock.h"
#include "Request.h"

// SKELETON: apart from the constructor, every function is a stub that does nothing and returns a placeholder.

GPU::GPU(std::size_t blocksNum, std::size_t blockSize)
    : blocksNum(blocksNum),
      blockSize(blockSize),
      memory(blocksNum, nullptr),
      modelIds(blocksNum),
      prefixKeys(blocksNum),
      reservations(),
      reservedTotal(0),
      evictions(0),
      cacheHits(0) {}

std::size_t GPU::availableSlots() const {
    return 0;  // TODO: blocksNum - active blocks - reserved blocks
}

std::size_t GPU::getBlocksForMemory(std::size_t memory) const {
    return 0;  // TODO: the number of blocks for that many integers, rounded up
}

std::size_t GPU::getBlockSize() const {
    return 0;  // TODO
}

void GPU::reserve(std::size_t n, const Request& request) {
    // TODO: add n to the reservation of the request (by its id) and to the total
}

void GPU::unreserve(std::size_t n, const Request& request) {
    // TODO: remove n from the reservation of the request and from the total
}

std::size_t GPU::allocateBlock(const Request& request) {
    // TODO: lowest empty slot, otherwise evict the idle block with the lowest slot; use one reserved block;
    // request.allocateOneBlock(*this, slot) creates the block; the request acquires it
    return 0;
}

void GPU::addMemoryBlock(const GenerativeRequest& request, std::size_t slot) {
    // TODO: a new KVBlock in the slot
}

void GPU::addMemoryBlock(const EmbeddingRequest& request, std::size_t slot) {
    // TODO: a new EmbeddingWorkspace in the slot
}

void GPU::acquire(std::size_t slot) {
    // TODO: one more reference to the block in the slot
}

void GPU::release(std::size_t slot) {
    // TODO: one reference less; on the last one ask the block (onLastRelease), and delete a block without a key
}

void GPU::copyMemoryFromOtherGPU(const GPU& other, const std::vector<std::size_t>& blocks) {
    // TODO: copy the cached blocks and their keys, never evicting a block of the chain being copied
}

void GPU::assignPrefixToBlock(std::size_t block, const std::vector<std::string>& prefixTokens, const std::string& modelId) {
    // TODO: record the key of the block, unless another block already has the same model and key
}

int GPU::readFromBlock(std::size_t blockId, std::size_t offset) const {
    return 0;  // TODO
}

void GPU::writeToBlock(std::size_t blockId, std::size_t offset, int value) {
    // TODO
}

PrefixMatch GPU::findLongestCachedPrefix(const std::string& modelId, std::size_t embeddingSize,
                                         const std::vector<std::string>& promptTokens) const {
    // TODO: the chain of cached blocks for the first t, 2t, 3t, ... prompt tokens.
    // Create a PrefixMatch with braces: "PrefixMatch result;" or "PrefixMatch()" give -Weffc++ warnings.
    return PrefixMatch{0, std::vector<std::size_t>()};
}
