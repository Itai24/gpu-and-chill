#include "Request.h"
#include "Model.h"
#include "GPU.h"

// The members are initialized in the order they are declared in Request.h.
// The model is stored as a non-owning reference: the server owns the models.
Request::Request(int id, const Model& model, int admissionCycle, std::string prompt)
    : _id(id), _model(model), _admissionCycle(admissionCycle), _tokens(model.tokenizer(prompt)),
      _memoryBlocks(), _currentReservedBlocks(0) {}

// Used by clone(): a copy of other, but bound to the given model instead of other._model.
Request::Request(const Request& other, const Model& model)
    : _id(other._id), _model(model), _admissionCycle(other._admissionCycle), _tokens(other._tokens),
      _memoryBlocks(other._memoryBlocks), _currentReservedBlocks(other._currentReservedBlocks) {}

int Request::getId() const {
    return _id;
}

const Model& Request::getModel() const {
    return _model;
}

int Request::getAdmissionCycle() const {
    return _admissionCycle;
}

void Request::deallocateMemory(GPU& gpu) {
    for (std::size_t slot : _memoryBlocks) {
        gpu.release(slot);
    }
    _memoryBlocks.clear();

    std::size_t unused = getNeedToUnreserve();
    if (unused > 0) {
        gpu.unreserve(unused, *this);
    }
    _currentReservedBlocks = 0;
}
