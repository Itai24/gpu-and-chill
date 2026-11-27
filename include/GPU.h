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

class GPU{
public:
    GPU(std::size_t blocksNum, std::size_t blockSize);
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
    void copyMemoryFromOtherGPU(const GPU& other,const std::vector<std::size_t>& blocks);
    void assignPrefixToBlock(std::size_t block, const std::vector<std::string>& prefixTokens, const std::string& modelId);
    int readFromBlock(std::size_t blockId, std::size_t offset) const;
    void writeToBlock(std::size_t blockId, std::size_t offset, int value);
    PrefixMatch findLongestCachedPrefix(const std::string& modelId, std::size_t embeddingSize,
                                        const std::vector<std::string>& promptTokens) const;
private:
    std::size_t blocksNum;
    std::size_t blockSize;
    std::vector<MemoryBlock*> memory;                        // one entry per slot, nullptr = empty slot

    // The cache key of every slot (parallel to memory). An empty prefix means that the block has no key.
    std::vector<std::string> modelIds;
    std::vector<std::vector<std::string> > prefixKeys;

    std::map<int, std::size_t> reservations;                 // request id -> blocks reserved and not allocated yet
    std::size_t reservedTotal;                               // the sum of all the reservations
    std::size_t evictions;                                   // for the summary line
    std::size_t cacheHits;                                   // for the summary line

    // TODO (step 3.7): the destructor and the rest of the Rule of 5.
    // TODO: the server will also need to read the two counters and to know whether a slot is idle.
};

#endif