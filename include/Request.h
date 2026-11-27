#ifndef REQUEST_H_
#define REQUEST_H_

#include <cstddef>
#include <string>
#include <vector>

class Model;
class GPU;

class Request {
protected:
    int _id;
    const Model& _model;
    int _admissionCycle;
    std::vector<std::string> _tokens;
    std::vector<std::size_t> _memoryBlocks;  // GPU slot indices of the blocks this request holds, in order
    std::size_t _currentReservedBlocks;     // blocks reserved on the GPU and not used yet
public:
    Request(int id, const Model& model, int admissionCycle, std::string prompt);
    virtual ~Request() = default;
    virtual std::size_t getNeededMemory(const GPU& gpu) const = 0;
    virtual std::size_t getMaxNeededMemory() const = 0;
    virtual std::vector<std::string> getCacheableTokens() const = 0;
    virtual void allocateOneBlock(GPU& gpu, std::size_t slot) const = 0;
    virtual Request* clone(const Model& model) const = 0;
    void deallocateMemory(GPU& gpu);
    virtual void act(GPU& gpu) = 0;
    virtual bool finished() const = 0;
    virtual void reserveMemory(GPU& gpu) = 0;
    virtual std::string getOutput() const = 0;
    virtual std::size_t getNeedToUnreserve() const = 0;
    int getId() const;
    const Model& getModel() const;
    int getAdmissionCycle() const;
protected:
    // Copies everything from other except the model: the copy refers to the given model. Used by clone().
    Request(const Request& other, const Model& model);
};

class GenerativeRequest : public Request {
private:
    std::string _scriptedOutput;
    std::size_t _maxOutputTokens;
    std::vector<std::string> _scriptedTokens;  // _scriptedOutput as tokens, cut to _maxOutputTokens
    std::vector<std::string> _prefix;          // tokens processed so far (prompt, then output); its size is the position
    GenerativeRequest(const GenerativeRequest& other, const Model& model);   // used by clone()
public:
    GenerativeRequest(int id, const Model& model, int admissionCycle, std::string prompt, std::string scriptedOutput,
                      std::size_t maxOutputTokens);
    std::size_t getNeededMemory(const GPU& gpu) const override;
    std::size_t getMaxNeededMemory() const override;
    std::vector<std::string> getCacheableTokens() const override;
    std::string getOutput() const override;
    bool finished() const override;
    std::size_t getNeedToUnreserve() const override;
    void allocateOneBlock(GPU& gpu, std::size_t slot) const override;
    Request* clone(const Model& model) const override;
    void reserveMemory(GPU& gpu) override;
    void act(GPU& gpu) override;
};

class EmbeddingRequest : public Request {
private:
    std::size_t _processed;      // prompt tokens already added to the running sum
    std::vector<int> _result;    // the final embedding (the mean), kept here because the workspace is deleted at the end
    EmbeddingRequest(const EmbeddingRequest& other, const Model& model);   // used by clone()
public:
    EmbeddingRequest(int id, const Model& model, int admissionCycle, std::string prompt);
    std::size_t getNeededMemory(const GPU& gpu) const override;
    std::size_t getMaxNeededMemory() const override;
    std::vector<std::string> getCacheableTokens() const override;
    std::string getOutput() const override;
    bool finished() const override;
    std::size_t getNeedToUnreserve() const override;
    void allocateOneBlock(GPU& gpu, std::size_t slot) const override;
    Request* clone(const Model& model) const override;
    void reserveMemory(GPU& gpu) override;
    void act(GPU& gpu) override;
};

#endif
