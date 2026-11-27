#ifndef GPU_H_
#define GPU_H_

#include <cstddef>
#include <map>
#include <string>
#include <vector>

struct PrefixMatch {
    std::size_t matchedTokens;
    std::vector<std::size_t> blockIds;
};

class MemoryBlock;
class Request;
class GenerativeRequest;
class EmbeddingRequest;

class GPU {
public:
    GPU(std::size_t blocksNum, std::size_t blockSize);
    // Rule of 5: the GPU owns its blocks.
    ~GPU();
    GPU(const GPU& other);
    GPU& operator=(const GPU& other);
    GPU(GPU&& other) noexcept;
    GPU& operator=(GPU&& other) noexcept;
    std::size_t availableSlots() const;
    std::size_t getBlocksForMemory(std::size_t memory) const;
    std::size_t getBlockSize() const;
    void reserve(std::size_t n, const Request& request);
    void unreserve(std::size_t n, const Request& request);
    std::size_t allocateBlock(const Request& request);
    void addMemoryBlock(const GenerativeRequest& request, std::size_t slot);
    void addMemoryBlock(const EmbeddingRequest& request, std::size_t slot);
    void acquire(std::size_t slot);
    void release(std::size_t slot);
    void copyMemoryFromOtherGPU(const GPU& other, const std::vector<std::size_t>& slots);
    void assignPrefixToBlock(std::size_t slot, const std::vector<std::string>& prefixTokens, const std::string& modelId);
    int readFromBlock(std::size_t slot, std::size_t offset) const;
    void writeToBlock(std::size_t slot, std::size_t offset, int value);
    PrefixMatch findLongestCachedPrefix(const std::string& modelId, std::size_t embeddingSize,
                                        const std::vector<std::string>& promptTokens) const;
    // For the server: the two counters of the summary line, and whether a slot holds a block that nobody holds.
    std::size_t getEvictions() const;
    std::size_t getCacheHits() const;
    bool isIdle(std::size_t slot) const;

private:
    std::size_t blocksNum;
    std::size_t blockSize;
    std::vector<MemoryBlock*> memory;                        // one entry per slot, nullptr = empty slot

    // The cache key of a slot: which model computed its block, and for which tokens.
    struct SlotKey {
        std::string modelId;
        std::vector<std::string> prefix;   // all the tokens up to the last one in the block; empty = no key
        SlotKey();
    };
    std::vector<SlotKey> keys;                               // keys[i] belongs to memory[i]

    std::map<int, std::size_t> reservations;                 // request id -> blocks reserved and not allocated yet
    std::size_t reservedTotal;                               // the sum of all the reservations
    std::size_t evictions;                                   // for the summary line
    std::size_t cacheHits;                                   // for the summary line
    static const std::size_t NOT_FOUND = static_cast<std::size_t>(-1);   // "no such slot": never a real slot number

    // lowest empty slot, else the lowest idle one that is not protected (an empty vector protects nothing)
    std::size_t findSlotForNewBlock(const std::vector<bool>& isProtected = std::vector<bool>()) const;
    // the slot with this model and prefix, or NOT_FOUND
    std::size_t findSlotWithKey(const std::string& modelId, const std::vector<std::string>& prefix) const;
    void clearSlot(std::size_t slot);                        // deletes the block and its key: the slot is empty
    void evictBlock(std::size_t slot);                       // clears the idle block in the slot and counts it
    void deleteBlocks();                                     // deletes every block
    void copyBlocks(const GPU& other);                       // clones the blocks of other into the empty slots
    void leaveEmpty();                                       // the state of a GPU that was moved from
};

#endif
