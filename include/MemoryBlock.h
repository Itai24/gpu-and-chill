#ifndef MEMORY_BLOCK_H_
#define MEMORY_BLOCK_H_

#include <cstddef>

enum class IdleAction { KeepCached, Destroy };

/** A block of integers in one GPU slot, with a reference count. */
class MemoryBlock {
protected:
    std::size_t size;
    int refCount;
    int* data;
public:
    /** Creates a block of size zeros with reference count 0. */
    MemoryBlock(std::size_t size);
    /** Frees the data array. */
    virtual ~MemoryBlock();
    /** Copies the data into a new array. The copy has reference count 0. */
    MemoryBlock(const MemoryBlock& other);
    /** Replaces the data with a copy of other's. The reference count becomes 0. */
    MemoryBlock& operator=(const MemoryBlock& other);
    /** Takes over the data and reference count of other, which is left empty. */
    MemoryBlock(MemoryBlock&& other) noexcept;
    /** Frees this data and takes over other's, which is left empty. */
    MemoryBlock& operator=(MemoryBlock&& other) noexcept;
    /** What should happen to this kind of block when nobody holds it. */
    virtual IdleAction onLastRelease() const = 0;
    /** A new copy of the same concrete type. The caller owns it. */
    virtual MemoryBlock* clone() const = 0;
    /** Returns the integer at this offset. */
    int readFromBlock(std::size_t offset) const;
    /** Sets the integer at this offset. */
    void writeToBlock(std::size_t offset, int value);
    /** Adds one reference. */
    void acquire();
    /** Drops one reference and returns onLastRelease(). */
    IdleAction release();
    /** How many references the block has. */
    int getRefCount() const;
private:
    /** Allocates and fills a new array from other. Does not free the old one. */
    void copy(const MemoryBlock& other);
};

/** Holds the KV vectors of a generative request. Kept as cache when idle. */
class KVBlock : public MemoryBlock {
public:
    /** Creates a KV block of size zeros. */
    KVBlock(std::size_t size);
    /** Returns KeepCached. */
    virtual IdleAction onLastRelease() const;
    /** A new copy of this KVBlock. */
    virtual MemoryBlock* clone() const;
};

/** Scratch memory of an embedding request. Destroyed when released. */
class EmbeddingWorkspace : public MemoryBlock {
public:
    /** Creates a workspace block of size zeros. */
    EmbeddingWorkspace(std::size_t size);
    /** Returns Destroy. */
    virtual IdleAction onLastRelease() const;
    /** A new copy of this EmbeddingWorkspace. */
    virtual MemoryBlock* clone() const;
};

#endif
