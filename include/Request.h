#ifndef REQUEST_H_
#define REQUEST_H_

#include <cstddef>
#include <string>
#include <vector>

class Model;
class GPU;

/** One job sent to the server. It holds slot numbers, not blocks, and does not own its model. */
class Request {
protected:
    int _id;
    const Model& _model;
    int _admissionCycle;
    std::vector<std::string> _tokens;
    std::vector<std::size_t> _memoryBlocks;  // GPU slot indices of the blocks this request holds, in order
    std::size_t _currentReservedBlocks;     // blocks reserved on the GPU and not used yet
public:
    /** Splits the prompt into tokens with the model's tokenizer. */
    Request(int id, const Model& model, int admissionCycle, std::string prompt);
    /** Virtual, because requests are deleted through Request pointers. */
    virtual ~Request() = default;
    /** The number of integers the request still has to write on this GPU (cached tokens are not counted). */
    virtual std::size_t getNeededMemory(const GPU& gpu) const = 0;
    /** The same without any cache. Used for rejection and by ShortestJobPolicy. */
    virtual std::size_t getMaxNeededMemory() const = 0;
    /** The tokens that can be found in the cache. */
    virtual std::vector<std::string> getCacheableTokens() const = 0;
    /** Double dispatch: asks the GPU to put this request's kind of block in the slot. */
    virtual void allocateOneBlock(GPU& gpu, std::size_t slot) const = 0;
    /** A new copy of the same concrete type that refers to the given model. The caller owns it. */
    virtual Request* clone(const Model& model) const = 0;
    /** Releases every block the request holds and gives back its unused reservation. */
    void deallocateMemory(GPU& gpu);
    /** Does one unit of work (one token). */
    virtual void act(GPU& gpu) = 0;
    /** True when there is no work left. */
    virtual bool finished() const = 0;
    /** Called on admission: acquires cached blocks and reserves the blocks still needed. */
    virtual void reserveMemory(GPU& gpu) = 0;
    /** The output as printed in the finished line. */
    virtual std::string getOutput() const = 0;
    /** Blocks reserved and not used yet. */
    virtual std::size_t getNeedToUnreserve() const = 0;
    /** The id from the configuration file. */
    int getId() const;
    /** The model that handles this request. */
    const Model& getModel() const;
    /** The cycle in which the request arrives at the server. */
    int getAdmissionCycle() const;
protected:
    /** Copies everything from other except the model: the copy refers to the given model. Used by clone(). */
    Request(const Request& other, const Model& model);
};

/** Processes the prompt and then generates the scripted output, one token per act(). */
class GenerativeRequest : public Request {
private:
    std::string _scriptedOutput;
    std::size_t _maxOutputTokens;
    std::vector<std::string> _scriptedTokens;  // _scriptedOutput as tokens, cut to _maxOutputTokens
    std::vector<std::string> _prefix;          // tokens processed so far (prompt, then output); its size is the position
    /** Copy bound to another model. Used by clone(). */
    GenerativeRequest(const GenerativeRequest& other, const Model& model);
public:
    /** Also tokenizes the scripted output and cuts it to maxOutputTokens. */
    GenerativeRequest(int id, const Model& model, int admissionCycle, std::string prompt, std::string scriptedOutput,
                      std::size_t maxOutputTokens);
    /** embeddingSize * (prompt tokens - cached tokens + maxOutputTokens). */
    std::size_t getNeededMemory(const GPU& gpu) const override;
    /** embeddingSize * (prompt tokens + maxOutputTokens). */
    std::size_t getMaxNeededMemory() const override;
    /** The prompt tokens. */
    std::vector<std::string> getCacheableTokens() const override;
    /** The generated tokens joined by single spaces. */
    std::string getOutput() const override;
    /** True after all prompt and output tokens were processed. */
    bool finished() const override;
    /** Blocks reserved and not used yet. */
    std::size_t getNeedToUnreserve() const override;
    /** Asks the GPU for a KVBlock in this slot. */
    void allocateOneBlock(GPU& gpu, std::size_t slot) const override;
    /** A new copy of this GenerativeRequest that refers to the given model. */
    Request* clone(const Model& model) const override;
    /** Acquires the cached prefix of the prompt and reserves the blocks still needed. */
    void reserveMemory(GPU& gpu) override;
    /**
     * Computes the KV vector of the next token, taking a new block when needed.
     * A block that becomes full gets its cache key.
     */
    void act(GPU& gpu) override;
};

/** Computes the mean of the prompt's token vectors, one token per act(). */
class EmbeddingRequest : public Request {
private:
    std::size_t _processed;      // prompt tokens already added to the running sum
    std::vector<int> _result;    // the final embedding (the mean), kept here because the workspace is deleted at the end
    /** Copy bound to another model. Used by clone(). */
    EmbeddingRequest(const EmbeddingRequest& other, const Model& model);
public:
    /** Creates an embedding request with no token processed yet. */
    EmbeddingRequest(int id, const Model& model, int admissionCycle, std::string prompt);
    /** 2 * embeddingSize: the running sum and the current token. */
    std::size_t getNeededMemory(const GPU& gpu) const override;
    /** 2 * embeddingSize, whatever the length of the prompt. */
    std::size_t getMaxNeededMemory() const override;
    /** Empty: embedding requests are not cached. */
    std::vector<std::string> getCacheableTokens() const override;
    /** The mean vector, as [v1, v2, ...]. */
    std::string getOutput() const override;
    /** True after every prompt token was added to the sum. */
    bool finished() const override;
    /** Blocks reserved and not used yet. */
    std::size_t getNeedToUnreserve() const override;
    /** Asks the GPU for an EmbeddingWorkspace in this slot. */
    void allocateOneBlock(GPU& gpu, std::size_t slot) const override;
    /** A new copy of this EmbeddingRequest that refers to the given model. */
    Request* clone(const Model& model) const override;
    /** Reserves the workspace blocks and creates them right away (on admission, as the PDF says). */
    void reserveMemory(GPU& gpu) override;
    /** Adds the next token's vector to the sum. After the last token, divides to get the mean. */
    void act(GPU& gpu) override;
};

#endif
