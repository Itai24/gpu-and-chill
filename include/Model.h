#ifndef MODEL_H_
#define MODEL_H_

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

class Request;
class GPU;

/** A deployed model: an id and an embedding size. */
class Model {
public:
    /** Splits the text on whitespace and removes every character that is not a letter or a digit. */
    std::vector<std::string> tokenizer(std::string text) const;
    /** Creates a model with this id and embedding size. */
    Model(const std::string& id, std::size_t embeddingSize);
    /** The id of the model. */
    const std::string& getId() const;
    /** The number of integers in one token vector. */
    std::size_t getEmbeddingSize() const;
    /**
     * Writes a reproducible vector for these tokens into the GPU block, starting at offset (supplied code).
     * Parameters: tokens, gpu, slot, offset.
     */
    void generateTokenEmbedding(const std::vector<std::string>&, GPU&, size_t, size_t) const;
private:
    std::string modelId;
    std::size_t embeddingSize;

    /** Hash helper: mixes one byte into the state (supplied code). */
    std::uint64_t mixByte(std::uint64_t state, unsigned char byte) const;
    /** Hash helper: mixes the length and bytes of a string into the state (supplied code). */
    std::uint64_t mixString(std::uint64_t state, const std::string& text) const;
};

#endif
