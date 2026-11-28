#ifndef SERVER_H_
#define SERVER_H_

#include <vector>
#include <string>
#include "Request.h"
#include "GPU.h"

struct GPUConfig{
    std::size_t memoryBytes;
};

struct ModelConfig{
    std::string id;
    std::size_t embeddingSize;
};

enum class RequestType { Generative, TextEmbedder };

struct RequestConfig{
    std::size_t id;
    RequestType type;
    std::string modelId;
    int admissionCycle;
    std::string prompt;
    std::string scriptedOutput;
    size_t maxOutputTokens;
};

struct Config{
    std::size_t blockSize;
    std::vector<GPUConfig> gpus;
    std::vector<ModelConfig> models;
    std::vector<RequestConfig> requests;
    std::string policy;
};

class Model;
class SchedulingPolicy;

/** The simulation: owns the GPUs, the models, the requests and the scheduling policy. */
class Server{
private:
    /** Reads the JSON configuration file and returns its contents (supplied code). */
    Config readConfig(std::string configPath) const;

    std::vector<GPU> gpus;
    std::vector<Model*> models;
    std::vector<Request*> nonSubmittedRequests;
    std::vector<Request*> waitingRequests;
    std::vector<Request*> activeRequests;
    SchedulingPolicy* policy;
public:
    /** Builds the server from a configuration file. All the requests start as not submitted. */
    Server(std::string configPath);
    /** Frees everything the server owns. */
    ~Server();
    /** Deep copy: GPUs, models, cycle, policy and requests. The cloned requests refer to the copy's own models. */
    Server(const Server& other);
    /** Replaces this server with a deep copy of other. The copies are made before the old data is freed. */
    Server& operator=(const Server& other);
    /** Takes over everything from other, which is left empty with cycle 0. */
    Server(Server&& other) noexcept;
    /** Frees this server's data and takes over other's. other is left empty with cycle 0. */
    Server& operator=(Server&& other) noexcept;
    /**
     * Runs one cycle: arrivals, admission, then act() on every active request.
     * Returns false and does nothing if no request is left.
     */
    bool step();
    /** Calls step() until it returns false, then prints the summary line. */
    void serve();
};

#endif