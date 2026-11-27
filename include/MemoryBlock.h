#ifndef MEMORY_BLOCK_H_
#define MEMORY_BLOCK_H_

#include <cstddef>

enum class IdleAction { KeepCached, Destroy };

class MemoryBlock {
protected:
    std::size_t size;
    int refCount;
    int* data;
public:
    MemoryBlock(std::size_t size);
    virtual ~MemoryBlock();
    MemoryBlock(const MemoryBlock& other);
    MemoryBlock& operator=(const MemoryBlock& other);
    MemoryBlock(MemoryBlock&& other) noexcept;
    MemoryBlock& operator=(MemoryBlock&& other) noexcept;
    virtual IdleAction onLastRelease() const = 0;
    virtual MemoryBlock* clone() const = 0;
    int readFromBlock(std::size_t offset) const;
    void writeToBlock(std::size_t offset, int value);
    void acquire();
    IdleAction release();
    int getRefCount() const;
private:
    void copy(const MemoryBlock& other);
};

class KVBlock : public MemoryBlock {
public:
    KVBlock(std::size_t size);
    virtual IdleAction onLastRelease() const;
    virtual MemoryBlock* clone() const;
};

class EmbeddingWorkspace : public MemoryBlock {
public:
    EmbeddingWorkspace(std::size_t size);
    virtual IdleAction onLastRelease() const;
    virtual MemoryBlock* clone() const;
};

#endif
