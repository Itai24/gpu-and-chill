#include "Request.h"
#include "Model.h"
#include "GPU.h"

GenerativeRequest::GenerativeRequest(int id, const Model& model, int admissionCycle, std::string prompt,
                                     std::string scriptedOutput, std::size_t maxOutputTokens)
    : Request(id, model, admissionCycle, prompt),
      _scriptedOutput(scriptedOutput),
      _maxOutputTokens(maxOutputTokens),
      _scriptedTokens(model.tokenizer(scriptedOutput)),
      _prefix() {
    // The whole scripted output is tokenized and then cut to the cap. Stopping early would need a second tokenizer in
    // Model, which only pays off when the scripted output is much longer than maxOutputTokens.
    if (_scriptedTokens.size() > maxOutputTokens) {
        _scriptedTokens.resize(maxOutputTokens);
    }
}

// Used by clone(): copies the whole state of other, but refers to the given model.
GenerativeRequest::GenerativeRequest(const GenerativeRequest& other, const Model& model)
    : Request(other, model),
      _scriptedOutput(other._scriptedOutput),
      _maxOutputTokens(other._maxOutputTokens),
      _scriptedTokens(other._scriptedTokens),
      _prefix(other._prefix) {}

std::size_t GenerativeRequest::getMaxNeededMemory() const {
    return _model.getEmbeddingSize() * (_maxOutputTokens + _tokens.size());
}

std::vector<std::string> GenerativeRequest::getCacheableTokens() const {
    return _tokens;
}

std::size_t GenerativeRequest::getNeededMemory(const GPU& gpu) const {
    PrefixMatch cachedPrefix = gpu.findLongestCachedPrefix(_model.getId(), _model.getEmbeddingSize(), _tokens);

    return _model.getEmbeddingSize() * (_tokens.size() + _maxOutputTokens - cachedPrefix.matchedTokens);
}

std::string GenerativeRequest::getOutput() const {
    if (_scriptedTokens.empty()) {
        return "";
    }

    std::string ret = _scriptedTokens[0];
    for (std::size_t i = 1; i < _scriptedTokens.size(); i++) {
        ret += ' ';
        ret += _scriptedTokens[i];
    }

    return ret;
}

bool GenerativeRequest::finished() const {
    return _prefix.size() == _tokens.size() + _scriptedTokens.size();
}

std::size_t GenerativeRequest::getNeedToUnreserve() const {
    return _currentReservedBlocks;
}

void GenerativeRequest::allocateOneBlock(GPU& gpu, std::size_t slot) const {
    gpu.addMemoryBlock(*this, slot);
}

Request* GenerativeRequest::clone(const Model& model) const {
    return new GenerativeRequest(*this, model);
}

void GenerativeRequest::reserveMemory(GPU& gpu) {
    PrefixMatch cachedPrefix = gpu.findLongestCachedPrefix(_model.getId(), _model.getEmbeddingSize(), _tokens);
    for (std::size_t blockId : cachedPrefix.blockIds) {
        gpu.acquire(blockId);
        _memoryBlocks.push_back(blockId);
    }
    _prefix.assign(_tokens.begin(), _tokens.begin() + cachedPrefix.matchedTokens);
    std::size_t blocksStillNeeded = gpu.getBlocksForMemory(getNeededMemory(gpu));
    if (blocksStillNeeded > 0) {
        gpu.reserve(blocksStillNeeded, *this);
    }
    _currentReservedBlocks = blocksStillNeeded;
}

void GenerativeRequest::act(GPU& gpu) {
    if (finished()) {
        return;
    }

    std::size_t pos = _prefix.size();   // the position of the token processed by this call

    std::size_t tokensPerBlock = gpu.getBlockSize() / _model.getEmbeddingSize();

    // A new block is needed when this token is the first one of a block (this uses one reserved block).
    // TODO: exception - tokensPerBlock is 0 (embedding size bigger than the block size)
    if (pos % tokensPerBlock == 0) {
        std::size_t slotId = gpu.allocateBlock(*this);
        _memoryBlocks.push_back(slotId);
        _currentReservedBlocks--;
    }

    // The next token: a prompt token (prefill) or, after the prompt, a scripted output token (decode).
    _prefix.push_back(pos < _tokens.size() ? _tokens[pos] : _scriptedTokens[pos - _tokens.size()]);
    std::size_t curSlot = _memoryBlocks.back();
    _model.generateTokenEmbedding(_prefix, gpu, curSlot, (pos % tokensPerBlock) * _model.getEmbeddingSize());

    // The block is full: its key is the whole prefix up to and including its last token.
    if (_prefix.size() % tokensPerBlock == 0) {
        gpu.assignPrefixToBlock(curSlot, _prefix, _model.getId());
    }
}
