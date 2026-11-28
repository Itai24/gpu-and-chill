#include <algorithm>
#include <fstream>
#include <stdexcept>
#include "json.hpp"

#include "Server.h"
#include "Model.h"
#include "GPU.h"
#include "Request.h"
#include "SchedulingPolicy.h"
#include "ServerPrinter.h"

using namespace std;
using json = nlohmann::json;

namespace {

template <typename T>
void deleteVector(std::vector<T *> &vec) {
    for (T *ptr : vec) {
        delete ptr;
    }
    vec.clear();
}

// Takes the vector to search, so a copy can look in the new models before they are its own.
const Model& findModel(const std::vector<Model *> &models, const std::string &id) {
    for (Model *model : models) {
        if (model->getId() == id) {
            return *model;
        }
    }
    // TODO: exception - no model with this id (reaching the end of the function is undefined behavior)
}

// False if on every GPU the blocks the request holds at the end of its run are more than the GPU has.
bool canEverFit(const Request &request, const std::vector<GPU> &gpus) {
    for (const GPU &gpu : gpus) {
        if (gpu.getBlocksForMemory(request.getMaxNeededMemory()) <= gpu.getBlocksNum()) {
            return true;
        }
    }
    return false;
}

// The index of the GPU the request is admitted to, or -1 if it does not fit on any of them.
int chooseGpu(const Request &request, const std::vector<GPU> &gpus) {
    const Model &model = request.getModel();
    const std::vector<std::string> tokens = request.getCacheableTokens();  // returns a copy, so take it once
    int best = -1;
    std::size_t bestCached = 0;
    std::size_t bestSlotsToTake = 0;

    for (std::size_t i = 0; i < gpus.size(); i++) {
        PrefixMatch match = gpus[i].findLongestCachedPrefix(model.getId(), model.getEmbeddingSize(), tokens);

        // An idle cached block takes a slot when it is acquired. One that another request holds costs nothing.
        std::size_t idle = 0;
        for (std::size_t slot : match.blockIds) {
            if (gpus[i].isIdle(slot)) {
                idle++;
            }
        }
        std::size_t slotsToTake = gpus[i].getBlocksForMemory(request.getNeededMemory(gpus[i])) + idle;
        if (slotsToTake > gpus[i].availableSlots()) {
            continue;
        }

        // Most cached blocks, then fewest slots to take. The comparisons are strict, so on a full tie the lower index stays.
        std::size_t cached = match.blockIds.size();
        if (best == -1 || cached > bestCached || (cached == bestCached && slotsToTake < bestSlotsToTake)) {
            best = static_cast<int>(i);
            bestCached = cached;
            bestSlotsToTake = slotsToTake;
        }
    }
    return best;
}

// If another GPU has a longer cached prefix of the prompt than the target, copies its blocks to the target.
void copyLongerPrefix(const Request &request, std::vector<GPU> &gpus, std::size_t target) {
    const Model &model = request.getModel();
    const std::vector<std::string> tokens = request.getCacheableTokens();
    PrefixMatch longest = gpus[target].findLongestCachedPrefix(model.getId(), model.getEmbeddingSize(), tokens);
    std::size_t source = target;

    for (std::size_t i = 0; i < gpus.size(); i++) {
        PrefixMatch match = gpus[i].findLongestCachedPrefix(model.getId(), model.getEmbeddingSize(), tokens);
        if (match.matchedTokens > longest.matchedTokens) {  // strictly longer, so on a tie the lower index stays
            longest = match;
            source = i;
        }
    }

    if (source != target) {
        gpus[target].copyMemoryFromOtherGPU(gpus[source], longest.blockIds);
    }
}

} // namespace

Server::Server(string configPath)
    : curCycle(0),
      gpus(),
      models(),
      nonSubmittedRequests(),
      waitingRequests(),
      activeRequests(),
      activeGpus(),
      policy(nullptr) {
    Config config = readConfig(configPath);

    // TODO: exception - block size is 0, or a model embedding size is 0 or does not divide the block size
    for (GPUConfig gpuConfig : config.gpus) {
        gpus.push_back(GPU(gpuConfig.memoryBytes / config.blockSize, config.blockSize));
    }

    // TODO: exception - two models with the same id (findModel always returns the first one)
    for (ModelConfig modelConfig : config.models) {
        models.push_back(new Model(modelConfig.id, modelConfig.embeddingSize));
    }

    // TODO: if anything from here on throws, the destructor does not run, so free what was already allocated
    // TODO: exception - a negative admission cycle (the request never arrives, so serve() never ends)
    // TODO: exception - two requests with the same id (the GPU keeps the reservations by id)
    for (RequestConfig reqConfig : config.requests) {
        if (reqConfig.type == RequestType::Generative) {
            nonSubmittedRequests.push_back(new GenerativeRequest(reqConfig.id, findModel(models, reqConfig.modelId),
                                                                 reqConfig.admissionCycle, reqConfig.prompt, reqConfig.scriptedOutput, reqConfig.maxOutputTokens));
        }
        else if (reqConfig.type == RequestType::TextEmbedder) {
            nonSubmittedRequests.push_back(new EmbeddingRequest(reqConfig.id, findModel(models, reqConfig.modelId),
                                                                reqConfig.admissionCycle, reqConfig.prompt));
        }
    }
    policy = getPolicyByName(config.policy);
}

Server::Server(const Server &other)
    : curCycle(other.curCycle),
      gpus(other.gpus),
      models(),
      nonSubmittedRequests(),
      waitingRequests(),
      activeRequests(),
      activeGpus(other.activeGpus),
      policy(nullptr) {
    // TODO: if a new or a clone throws here, the destructor does not run, so free what was already copied
    for (Model *model : other.models) {
        models.push_back(new Model(model->getId(), model->getEmbeddingSize()));
    }

    for (Request *req : other.activeRequests) {
        activeRequests.push_back(req->clone(findModel(models, req->getModel().getId())));
    }

    for (Request *req : other.nonSubmittedRequests) {
        nonSubmittedRequests.push_back(req->clone(findModel(models, req->getModel().getId())));
    }
    
    for (Request *req : other.waitingRequests) {
        waitingRequests.push_back(req->clone(findModel(models, req->getModel().getId())));
    }


    // A moved-from server has no policy, so there is nothing to clone.
    policy = other.policy != nullptr ? other.policy->clone() : nullptr;
}

Server::Server(Server &&other) noexcept
    : curCycle(other.curCycle),
      gpus(std::move(other.gpus)),
      models(std::move(other.models)),
      nonSubmittedRequests(std::move(other.nonSubmittedRequests)),
      waitingRequests(std::move(other.waitingRequests)),
      activeRequests(std::move(other.activeRequests)),
      activeGpus(std::move(other.activeGpus)),
      policy(other.policy) {
    other.curCycle = 0;
    other.policy = nullptr;
}

Server &Server::operator=(const Server &other) {
    // Copied first: it allocates, so it must not happen after the old data is freed.
    std::vector<GPU> newGpus = other.gpus;
    std::vector<std::size_t> newActiveGpus = other.activeGpus;
    std::vector<Model*> newModels = std::vector<Model*>();
    std::vector<Request *> newActiveRequests = std::vector<Request *>();
    std::vector<Request *> newWaitingRequests = std::vector<Request *>();
    std::vector<Request *> newNonSubmittedRequests = std::vector<Request *>();

    // TODO: if a new or a clone throws before clearMemory(), free the copies that were already made
    for (Model *model : other.models) {
        newModels.push_back(new Model(model->getId(), model->getEmbeddingSize()));
    }

    for (Request *req : other.activeRequests) {
        newActiveRequests.push_back(req->clone(findModel(newModels, req->getModel().getId())));
    }

    for (Request *req : other.nonSubmittedRequests) {
        newNonSubmittedRequests.push_back(req->clone(findModel(newModels, req->getModel().getId())));
    }

    for (Request *req : other.waitingRequests) {
        newWaitingRequests.push_back(req->clone(findModel(newModels, req->getModel().getId())));
    }

    // A moved-from server has no policy, so there is nothing to clone.
    SchedulingPolicy* newPolicy = other.policy != nullptr ? other.policy->clone() : nullptr;

    clearMemory();
    policy = newPolicy;
    curCycle = other.curCycle;

    gpus = std::move(newGpus);
    activeGpus = std::move(newActiveGpus);
    activeRequests = std::move(newActiveRequests);
    waitingRequests = std::move(newWaitingRequests);
    nonSubmittedRequests = std::move(newNonSubmittedRequests);
    models = std::move(newModels);


    return *this;
}

Server &Server::operator=(Server &&other) noexcept {
    if (this != &other) {
        clearMemory();

        curCycle = other.curCycle;
        other.curCycle = 0;
        policy = other.policy;
        other.policy = nullptr;

        gpus = std::move(other.gpus);
        activeGpus = std::move(other.activeGpus);
        models = std::move(other.models);
        activeRequests = std::move(other.activeRequests);
        waitingRequests = std::move(other.waitingRequests);
        nonSubmittedRequests = std::move(other.nonSubmittedRequests);
    }
    return *this;
}

Server::~Server() {
    clearMemory();
}

Config Server::readConfig(string configPath) const{
    std::ifstream input(configPath);
    json config;
    input >> config;
    // All the GPUs have the same block size.
    size_t blockSize = config["block_size"].get<size_t>();
    vector<GPUConfig> gpuConfigs;
    for(auto& gpu: config["gpus"]){
        size_t memoryBytes = gpu["memory_bytes"].get<size_t>();
        GPUConfig gpuConfig{memoryBytes};
        gpuConfigs.push_back(gpuConfig);
    }
    vector<ModelConfig> modelConfigs;
    for(auto& model: config["models"]){
        string id = model["id"].get<string>();
        size_t embeddingSize = model["embedding_size"].get<size_t>();
        ModelConfig modelConfig{id, embeddingSize};
        modelConfigs.push_back(modelConfig);
    }
    vector<RequestConfig> requestConfigs;
    for(auto& request: config["requests"]){
        size_t id = request["id"].get<size_t>();
        string typeStr = request["type"].get<string>();
        if(typeStr != "generative" && typeStr != "text_embedder"){
            throw invalid_argument("invalid request type");
        }
        RequestType type = typeStr=="generative"?RequestType::Generative:RequestType::TextEmbedder;
        string modelId = request["model"].get<string>();
        int admissionCycle = request["cycle"].get<int>();
        string prompt = request["prompt"].get<string>();
        string scriptedOutput = "";
        if (request.count("scripted_output") > 0) {
            scriptedOutput = request["scripted_output"].get<string>();
        }
        size_t maxOutputTokens = 0;
        if (request.count("max_output_tokens") > 0) {
            maxOutputTokens = request["max_output_tokens"].get<size_t>();
        }
        RequestConfig reqConfig{id, type, modelId, admissionCycle, prompt, scriptedOutput, maxOutputTokens};
        requestConfigs.push_back(reqConfig);
    }

    if (config.count("scheduling_policy") == 0) {
        throw invalid_argument("missing scheduling policy");
    }
    string policy = config["scheduling_policy"].get<string>();

    return Config{blockSize, gpuConfigs, modelConfigs, requestConfigs, policy};
}

bool Server::step() {
    if (nonSubmittedRequests.empty() && waitingRequests.empty() && activeRequests.empty()){ 
        return false;
    }
    
    // Arrivals. The requests that have not arrived yet are collected again, so nothing is erased while looping.
    std::vector<Request*> stillPending;
    for (Request* req : nonSubmittedRequests) {
        if (req->getAdmissionCycle() != curCycle) {
            stillPending.push_back(req);
        } else if (canEverFit(*req, gpus)) {
            waitingRequests.push_back(req);
        } else {
            ServerPrinter::printRejected(req->getId(), curCycle);
            delete req;
        }
    }
    nonSubmittedRequests = std::move(stillPending);

    // We need to create a new vector because choose accepts only vectors of const requests.
    std::vector<const Request*> eligible(waitingRequests.begin(), waitingRequests.end());
    std::vector<int> reqOrder = policy->choose(eligible, gpus);

    // Admission, in the order of the policy. A request that does not fit stays waiting.
    for (int i : reqOrder) {
        Request* req = waitingRequests[i];
        int gpuIndex = chooseGpu(*req, gpus);
        if (gpuIndex == -1) {
            continue;
        }
        copyLongerPrefix(*req, gpus, gpuIndex);  // before reserving, so the copied blocks are acquired
        req->reserveMemory(gpus[gpuIndex]);
        activeRequests.push_back(req);
        activeGpus.push_back(gpuIndex);
        waitingRequests[i] = nullptr;  // removed after the loop, so the indices of reqOrder stay valid
    }
    waitingRequests.erase(std::remove(waitingRequests.begin(), waitingRequests.end(), nullptr), waitingRequests.end());

    // Act, in the order of activation. The requests that did not finish are collected again together with their GPUs,
    // so the two vectors stay in step.
    std::vector<Request*> stillActive;
    std::vector<std::size_t> stillActiveGpus;
    for (std::size_t i = 0; i < activeRequests.size(); i++) {
        Request* req = activeRequests[i];
        std::size_t gpuI = activeGpus[i];

        req->act(gpus[gpuI]);

        if (req->finished()) {
            ServerPrinter::printFinished(req->getId(), curCycle, gpuI, req->getOutput());
            req->deallocateMemory(gpus[gpuI]);
            delete req;
        } else {
            stillActive.push_back(req);
            stillActiveGpus.push_back(gpuI);
        }
    }
    activeRequests = std::move(stillActive);
    activeGpus = std::move(stillActiveGpus);

    curCycle++;
    return true;
}

void Server::serve() {
    while (step()){}

    std::size_t totalCacheHits = 0;
    std::size_t totalEvictions = 0;
    for(const GPU& gpu: gpus){
        totalCacheHits += gpu.getCacheHits();
        totalEvictions += gpu.getEvictions();
    }

    ServerPrinter::printSummary(curCycle, totalCacheHits, totalEvictions);
    
}

SchedulingPolicy *Server::getPolicyByName(std::string name) const {
    if (name == "arrivalOrder") {
        return new ArrivalOrderPolicy();
    }
    else if (name == "shortestJob") {
        return new ShortestJobPolicy();
    }
    else if (name == "longestPrefix") {
        return new LongestPrefixPolicy();
    }
    // TODO: exception - unknown scheduling policy name
}

void Server::clearMemory() {
    deleteVector(waitingRequests);
    deleteVector(activeRequests);
    activeGpus.clear();
    deleteVector(nonSubmittedRequests);
    deleteVector(models);
    delete policy;
    policy = nullptr;
}
