#include <stdexcept>
#include "MemoryBlock.h"

MemoryBlock::MemoryBlock(std::size_t size)
    : size(size), refCount(0), data(new int[size]()) {}

MemoryBlock::~MemoryBlock() {
    delete[] data;
}

MemoryBlock::MemoryBlock(const MemoryBlock& other)
    : size(other.size), refCount(0), data(nullptr) {
    copy(other);
}

MemoryBlock& MemoryBlock::operator=(const MemoryBlock& other) {
    if (this != &other) {
        int* oldData = data;
        copy(other);        // if it throws, nothing has changed yet
        delete[] oldData;
    }
    return *this;
}

MemoryBlock::MemoryBlock(MemoryBlock&& other) noexcept
    : size(other.size), refCount(other.refCount), data(other.data) {
    other.data = nullptr;
    other.size = 0;
    other.refCount = 0;
}

MemoryBlock& MemoryBlock::operator=(MemoryBlock&& other) noexcept {
    if (this != &other) {
        delete[] data;
        size = other.size;
        refCount = other.refCount;
        data = other.data;

        other.data = nullptr;
        other.size = 0;
        other.refCount = 0;
    }
    return *this;
}

int MemoryBlock::readFromBlock(std::size_t offset) const {
    if (offset >= size) {
        throw std::out_of_range("MemoryBlock: offset is out of range");
    }
    return data[offset];
}

void MemoryBlock::writeToBlock(std::size_t offset, int value) {
    if (offset >= size) {
        throw std::out_of_range("MemoryBlock: offset is out of range");
    }
    data[offset] = value;
}

void MemoryBlock::acquire() {
    refCount++;
}

IdleAction MemoryBlock::release() {
    if (refCount == 0) {
        throw std::logic_error("MemoryBlock: released without a reference");
    }
    refCount--;
    return onLastRelease();
}

void MemoryBlock::copy(const MemoryBlock& other) {
    int* newData = new int[other.size];   // the only line that can throw, so it comes first
    for (std::size_t i = 0; i < other.size; i++) {
        newData[i] = other.data[i];
    }
    data = newData;
    size = other.size;
    refCount = 0;
}

int MemoryBlock::getRefCount() const {
    return refCount;
}

KVBlock::KVBlock(std::size_t size) : MemoryBlock(size) {}

IdleAction KVBlock::onLastRelease() const {
    return IdleAction::KeepCached;
}

MemoryBlock* KVBlock::clone() const {
    return new KVBlock(*this);
}

EmbeddingWorkspace::EmbeddingWorkspace(std::size_t size) : MemoryBlock(size) {}

IdleAction EmbeddingWorkspace::onLastRelease() const {
    return IdleAction::Destroy;
}

MemoryBlock* EmbeddingWorkspace::clone() const {
    return new EmbeddingWorkspace(*this);
}
