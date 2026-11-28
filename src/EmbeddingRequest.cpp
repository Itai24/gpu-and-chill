#include "Request.h"
#include "Model.h"
#include "GPU.h"

EmbeddingRequest::EmbeddingRequest(int id, const Model& model, int admissionCycle, std::string prompt)
    : Request(id, model, admissionCycle, prompt),
      _processed(0),
      _result() {}

// Used by clone(): copies the whole state of other, but refers to the given model.
EmbeddingRequest::EmbeddingRequest(const EmbeddingRequest& other, const Model& model)
    : Request(other, model),
      _processed(other._processed),
      _result(other._result) {}

// An embedding request needs the running sum and the current token: 2 * embeddingSize integers, whatever the
// length of the prompt. Nothing is cached, so the GPU does not matter.
std::size_t EmbeddingRequest::getNeededMemory(const GPU& gpu) const {
    return 2 * _model.getEmbeddingSize();
}

std::size_t EmbeddingRequest::getMaxNeededMemory() const {
    return 2 * _model.getEmbeddingSize();
}

std::vector<std::string> EmbeddingRequest::getCacheableTokens() const {
    return std::vector<std::string>();
}

bool EmbeddingRequest::finished() const {
    return _processed == _tokens.size();
}

std::size_t EmbeddingRequest::getNeedToUnreserve() const {
    return _currentReservedBlocks;
}

void EmbeddingRequest::allocateOneBlock(GPU& gpu, std::size_t slot) const {
    gpu.addMemoryBlock(*this, slot);
}

Request* EmbeddingRequest::clone(const Model& model) const {
    return new EmbeddingRequest(*this, model);
}

// No cached prefix to acquire: only reserve the blocks of the workspace.
void EmbeddingRequest::reserveMemory(GPU& gpu) {
    std::size_t blocksStillNeeded = gpu.getBlocksForMemory(getNeededMemory(gpu));
    if (blocksStillNeeded > 0) {
        gpu.reserve(blocksStillNeeded, *this);
    }
    _currentReservedBlocks = blocksStillNeeded;
}

std::string EmbeddingRequest::getOutput() const {
    std::vector<int> values = _result;
    if (values.empty()) {
        // An empty prompt never calls act(), so there is no result: the sum of nothing is zero,
        // so the embedding is embeddingSize zeros (and there is no division by the token count 0).
        values.assign(_model.getEmbeddingSize(), 0);
    }

    std::string output = "[";
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (i > 0) {
            output += ", ";
        }
        output += std::to_string(values[i]);
    }
    output += "]";
    return output;
}

void EmbeddingRequest::act(GPU& gpu) {
    if (finished()) {
        return;
    }

    // Create the workspace blocks that are still reserved and not created yet. On the first call this creates all
    // of them; on later calls (also after a copy of the server) nothing is left to create. The blocks start as
    // zeros, so the running sum starts at zero.
    while (_currentReservedBlocks > 0) {
        std::size_t slot = gpu.allocateBlock(*this);
        _memoryBlocks.push_back(slot);
        _currentReservedBlocks--;
    }

    // The workspace is 2 * embeddingSize integers: the running sum at flat positions 0 .. e-1 and the vector of the
    // current token at e .. 2e-1. position k is in workspace block k / blockSize at offset k % blockSize.
    // Because embeddingSize divides blockSize, a whole vector is always inside one block:
    //   the sum is in the first block, at offsets 0 .. e-1
    //   the token's vector is in block e / blockSize, at offsets (e % blockSize) .. (e % blockSize) + e-1
    std::size_t embeddingSize = _model.getEmbeddingSize();
    std::size_t blockSize = gpu.getBlockSize();
    // TODO: exception - blockSize is 0, or the workspace blocks are missing from _memoryBlocks
    std::size_t sumBlock = _memoryBlocks[0];
    std::size_t tokenBlock = _memoryBlocks[embeddingSize / blockSize];
    std::size_t tokenOffset = embeddingSize % blockSize;

    // An embedding request passes only the current token (not the whole prefix) to the model.
    std::vector<std::string> currentToken(1, _tokens[_processed]);
    _model.generateTokenEmbedding(currentToken, gpu, tokenBlock, tokenOffset);

    // Add the vector of the current token to the running sum.
    for (std::size_t i = 0; i < embeddingSize; ++i) {
        int sum = gpu.readFromBlock(sumBlock, i) + gpu.readFromBlock(tokenBlock, tokenOffset + i);
        gpu.writeToBlock(sumBlock, i, sum);
    }
    _processed++;

    // After the last token the result is the mean: the sum divided (integer division) by the number of tokens.
    // The sum can be negative, so divide by an int: dividing by a size_t would turn the sum into an unsigned number.
    if (finished()) {
        int tokensCount = static_cast<int>(_processed);
        _result.clear();
        for (std::size_t i = 0; i < embeddingSize; ++i) {
            _result.push_back(gpu.readFromBlock(sumBlock, i) / tokensCount);
        }
    }
}
