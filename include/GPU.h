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
    /** Creates a GPU with blocksNum empty slots, each holding blockSize integers. */
    GPU(std::size_t blocksNum, std::size_t blockSize);
    /** Deletes every block (the GPU owns its blocks). */
    ~GPU();
    /** Deep copy: clones every block and restores its reference count, keys, reservations and counters. */
    GPU(const GPU& other);
    /** Replaces this GPU with a deep copy of other. Unchanged if copying throws. */
    GPU& operator=(const GPU& other);
    /** Takes over the blocks of other, which is left with no slots. */
    GPU(GPU&& other) noexcept;
    /** Deletes this GPU's blocks and takes over other's, which is left with no slots. */
    GPU& operator=(GPU&& other) noexcept;
    /**
     * Slots that can still be reserved: all slots minus the active blocks and the reservations.
     * Empty and idle slots both count as available.
     */
    std::size_t availableSlots() const;
    /** How many blocks are needed to hold this many integers (rounded up). */
    std::size_t getBlocksForMemory(std::size_t memory) const;
    /** The number of integers in one block. */
    std::size_t getBlockSize() const;
    /** The total number of slots of this GPU. */
    std::size_t getBlocksNum() const;
    /** Reserves n slots for the request, to be allocated later. */
    void reserve(std::size_t n, const Request& request);
    /** Gives back up to n reserved slots of the request. */
    void unreserve(std::size_t n, const Request& request);
    /**
     * Uses one reserved slot: takes the lowest empty slot, or evicts the lowest idle block, and creates the
     * request's kind of block there, with reference count 1. Returns the slot.
     */
    std::size_t allocateBlock(const Request& request);
    /** Puts a new KVBlock in the slot (second half of the double dispatch). */
    void addMemoryBlock(const GenerativeRequest& request, std::size_t slot);
    /** Puts a new EmbeddingWorkspace in the slot (second half of the double dispatch). */
    void addMemoryBlock(const EmbeddingRequest& request, std::size_t slot);
    /** Adds a reference to a cached block and counts a cache hit. */
    void acquire(std::size_t slot);
    /** Drops a reference. With no references left, the block is deleted unless it is a KVBlock with a key. */
    void release(std::size_t slot);
    /**
     * Copies the cached blocks in these slots of other, with their keys, into this GPU as idle blocks.
     * Blocks that are already here are skipped. It stops when there is no more room.
     */
    void copyMemoryFromOtherGPU(const GPU& other, const std::vector<std::size_t>& slots);
    /** Gives a full block its cache key (model and prefix). Ignored if another block already has that key. */
    void assignPrefixToBlock(std::size_t slot, const std::vector<std::string>& prefixTokens, const std::string& modelId);
    /** Reads one integer from the block in the slot. */
    int readFromBlock(std::size_t slot, std::size_t offset) const;
    /** Writes one integer into the block in the slot. */
    void writeToBlock(std::size_t slot, std::size_t offset, int value);
    /**
     * The longest beginning of the prompt that is cached for this model, in full blocks.
     * Returns the number of matched tokens and the slots of the blocks, in order.
     */
    PrefixMatch findLongestCachedPrefix(const std::string& modelId, std::size_t embeddingSize,
                                        const std::vector<std::string>& promptTokens) const;
    /** How many idle blocks were deleted to make room (for the summary line). */
    std::size_t getEvictions() const;
    /** How many cached blocks were acquired (for the summary line). */
    std::size_t getCacheHits() const;
    /** True if the slot holds a block that no request holds. An empty slot is not idle. */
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

    /**
     * The lowest empty slot, else the lowest idle one that is not protected (an empty vector protects nothing).
     * Returns NOT_FOUND if there is none.
     */
    std::size_t findSlotForNewBlock(const std::vector<bool>& isProtected = std::vector<bool>()) const;
    /** The slot with this model and prefix, or NOT_FOUND. */
    std::size_t findSlotWithKey(const std::string& modelId, const std::vector<std::string>& prefix) const;
    /** Throws std::out_of_range if the slot does not exist or is empty. */
    void checkOccupied(std::size_t slot) const;
    /** Deletes the block and its key: the slot becomes empty. */
    void clearSlot(std::size_t slot);
    /** Clears the idle block in the slot and counts an eviction. */
    void evictBlock(std::size_t slot);
    /** Deletes every block. */
    void deleteBlocks();
    /** Clones the blocks of other into the empty slots, with the same reference counts. */
    void copyBlocks(const GPU& other);
    /** Sets the state of a GPU that was moved from. */
    void leaveEmpty();
};

#endif
