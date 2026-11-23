// Tests for Request, GenerativeRequest and EmbeddingRequest (PDF section 4.4.5).
//
// The real GPU is written in Phase 3, so this file defines a FAKE GPU: the member functions of GPU that the
// requests call are defined below. The fake keeps a log of every call, stores the numbers of the blocks, and
// checks the rules of the PDF. A broken rule is counted in FakeState::violations, and the tests check it is 0:
//   - allocateBlock consumes one reserved block of the request (a request must not allocate without one),
//   - unreserve never returns more blocks than the request has reserved,
//   - release never takes a reference count below 0, acquire only works on existing blocks,
//   - every read and write stays inside an existing block.
// The fake allocateBlock also does the double dispatch of the PDF: it calls request.allocateOneBlock, which has
// to call back the right addMemoryBlock overload.
//
// When the real GPU exists, remove -DFAKE_GPU from tests/Makefile, link GPU.o, and keep this file as the
// description of what a request expects from its GPU.
#ifndef FAKE_GPU
#error "test_request.cpp needs -DFAKE_GPU (see tests/Makefile)"
#endif

#include <cstddef>
#include <iostream>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "GPU.h"
#include "Model.h"
#include "Request.h"
#include "mini_test.h"

namespace {

struct FakeState {
    std::size_t blockSize;
    std::size_t nextSlot;
    std::map<std::size_t, std::vector<int> > blocks;   // slot -> the integers of the block
    std::map<std::size_t, int> refCount;               // slot -> reference count
    std::map<const Request*, std::size_t> reserved;    // request -> blocks reserved and not allocated yet
    std::vector<std::size_t> allocated;                // slots created by allocateBlock, in order
    std::vector<std::string> log;                      // every call that changes something, as text
    PrefixMatch cached;                                // what findLongestCachedPrefix returns
    int lookups;
    std::string lookupModelId;
    std::vector<std::string> lookupTokens;
    int violations;

    FakeState()
        : blockSize(0), nextSlot(0), blocks(), refCount(), reserved(), allocated(), log(), cached(), lookups(0),
          lookupModelId(), lookupTokens(), violations(0) {}
};

std::map<const GPU*, FakeState>& states() {
    static std::map<const GPU*, FakeState> all;
    return all;
}

FakeState& st(const GPU& gpu) {
    return states()[&gpu];
}

std::string num(std::size_t n) {
    return std::to_string(n);
}

std::string join(const std::vector<std::string>& words, const char* separator = " ") {
    std::string result;
    for (std::size_t i = 0; i < words.size(); ++i) {
        if (i > 0) {
            result += separator;
        }
        result += words[i];
    }
    return result;
}

}  // namespace

// ------------------------------------------------------------------------------------------ the fake GPU

GPU::GPU(std::size_t blocksNum, std::size_t blockSize) : blocksNum(blocksNum), blockSize(blockSize), memory() {
    states()[this] = FakeState();   // a new GPU can get the address of an old one: start clean
    states()[this].blockSize = blockSize;
}

std::size_t GPU::getBlockSize() const {
    return blockSize;
}

std::size_t GPU::getBlocksForMemory(std::size_t memory) const {
    return (memory + blockSize - 1) / blockSize;
}

void GPU::reserve(std::size_t n, const Request& request) {
    FakeState& f = st(*this);
    f.log.push_back("reserve " + num(n));
    f.reserved[&request] += n;
}

void GPU::unreserve(std::size_t n, const Request& request) {
    FakeState& f = st(*this);
    f.log.push_back("unreserve " + num(n));
    if (f.reserved[&request] < n) {
        ++f.violations;
    } else {
        f.reserved[&request] -= n;
    }
}

std::size_t GPU::allocateBlock(const Request& request) {
    FakeState& f = st(*this);
    if (f.reserved[&request] == 0) {
        ++f.violations;   // allocated without a reservation
    } else {
        --f.reserved[&request];
    }
    std::size_t slot = f.nextSlot++;
    f.allocated.push_back(slot);
    f.log.push_back("allocate " + num(slot));
    f.refCount[slot] = 1;   // the request acquires the new block right away
    request.allocateOneBlock(*this, slot);   // double dispatch: the request calls back addMemoryBlock
    return slot;
}

void GPU::addMemoryBlock(const GenerativeRequest&, std::size_t slot) {
    FakeState& f = st(*this);
    f.log.push_back("addMemoryBlock generative " + num(slot));
    f.blocks[slot] = std::vector<int>(f.blockSize, 0);
}

void GPU::addMemoryBlock(const EmbeddingRequest&, std::size_t slot) {
    FakeState& f = st(*this);
    f.log.push_back("addMemoryBlock embedding " + num(slot));
    f.blocks[slot] = std::vector<int>(f.blockSize, 0);
}

void GPU::acquire(std::size_t slot) {
    FakeState& f = st(*this);
    f.log.push_back("acquire " + num(slot));
    if (f.blocks.count(slot) == 0) {
        ++f.violations;
    } else {
        ++f.refCount[slot];
    }
}

void GPU::release(std::size_t slot) {
    FakeState& f = st(*this);
    f.log.push_back("release " + num(slot));
    if (f.blocks.count(slot) == 0 || f.refCount[slot] <= 0) {
        ++f.violations;
    } else {
        --f.refCount[slot];
    }
}

PrefixMatch GPU::findLongestCachedPrefix(const std::string& modelId, std::size_t,
                                         const std::vector<std::string>& promptTokens) const {
    FakeState& f = st(*this);
    ++f.lookups;
    f.lookupModelId = modelId;
    f.lookupTokens = promptTokens;
    return f.cached;
}

void GPU::assignPrefixToBlock(std::size_t block, const std::vector<std::string>& prefixTokens,
                              const std::string& modelId) {
    FakeState& f = st(*this);
    f.log.push_back("key " + num(block) + " [" + join(prefixTokens) + "] " + modelId);
    if (f.blocks.count(block) == 0) {
        ++f.violations;
    }
}

int GPU::readFromBlock(std::size_t blockId, std::size_t offset) const {
    FakeState& f = st(*this);
    if (f.blocks.count(blockId) == 0 || offset >= f.blockSize) {
        ++f.violations;
        return 0;
    }
    return f.blocks[blockId][offset];
}

void GPU::writeToBlock(std::size_t blockId, std::size_t offset, int value) {
    FakeState& f = st(*this);
    if (f.blocks.count(blockId) == 0 || offset >= f.blockSize) {
        ++f.violations;
        return;
    }
    f.blocks[blockId][offset] = value;
}

// ----------------------------------------------------------------------------------------------- helpers

namespace {

std::vector<std::string> takeLog(GPU& gpu) {
    FakeState& f = st(gpu);
    std::vector<std::string> log = f.log;
    f.log.clear();
    return log;
}

void checkLog(GPU& gpu, const std::vector<std::string>& expected, const char* file, int line) {
    std::vector<std::string> actual = takeLog(gpu);
    if (actual != expected) {
        ++mini::failedChecks();
        std::cerr << "  " << file << ":" << line << ": the calls to the GPU are different\n"
                  << "      expected: " << join(expected, " | ") << "\n"
                  << "      actual:   " << join(actual, " | ") << "\n";
    }
}

#define CHECK_LOG(gpu, ...) checkLog((gpu), std::vector<std::string>{__VA_ARGS__}, __FILE__, __LINE__)
#define CHECK_NO_LOG(gpu) checkLog((gpu), std::vector<std::string>(), __FILE__, __LINE__)
#define CHECK_CLEAN(gpu) CHECK_EQ(st(gpu).violations, 0)

// like CHECK, but prints what the case was (used in loops over many sizes and prompts)
#define CASE_CHECK(cond, context)                                                           \
    do {                                                                                    \
        if (!(cond)) {                                                                      \
            ++mini::failedChecks();                                                         \
            std::cerr << "  " << __FILE__ << ":" << __LINE__ << ": " << (context) << ": "   \
                      << #cond << "\n";                                                     \
        }                                                                                   \
    } while (0)

void setCached(GPU& gpu, std::size_t matchedTokens, const std::vector<std::size_t>& slots) {
    FakeState& f = st(gpu);
    f.cached.matchedTokens = matchedTokens;
    f.cached.blockIds = slots;
    for (std::size_t i = 0; i < slots.size(); ++i) {
        f.blocks[slots[i]] = std::vector<int>(f.blockSize, 0);
        f.refCount[slots[i]] = 0;
    }
}

std::size_t runToEnd(Request& request, GPU& gpu) {
    std::size_t steps = 0;
    while (!request.finished() && steps < 10000) {
        request.act(gpu);
        ++steps;
    }
    return steps;
}

// The vector the model writes for the last token of prefix, computed on a separate scratch GPU.
std::vector<int> modelVector(const Model& model, const std::vector<std::string>& prefix, std::size_t blockSize) {
    GPU scratch(1, blockSize);
    st(scratch).blocks[0] = std::vector<int>(blockSize, 0);
    model.generateTokenEmbedding(prefix, scratch, 0, 0);
    const std::vector<int>& block = st(scratch).blocks[0];
    return std::vector<int>(block.begin(), block.begin() + model.getEmbeddingSize());
}

// Do the blocks that a generative request created hold the vectors the model writes for its tokens?
// sequence is the prompt followed by the output; the first cachedTokens tokens were not computed by the request.
bool generativeBlocksAreRight(GPU& gpu, const Model& model, const std::vector<std::string>& sequence,
                              std::size_t cachedTokens) {
    FakeState& f = st(gpu);
    std::size_t e = model.getEmbeddingSize();
    std::size_t t = f.blockSize / e;
    for (std::size_t p = cachedTokens; p < sequence.size(); ++p) {
        std::size_t slot = f.allocated[p / t - cachedTokens / t];
        std::size_t offset = (p % t) * e;
        std::vector<std::string> prefix(sequence.begin(), sequence.begin() + p + 1);
        std::vector<int> expected = modelVector(model, prefix, f.blockSize);
        for (std::size_t i = 0; i < e; ++i) {
            if (f.blocks[slot][offset + i] != expected[i]) {
                return false;
            }
        }
    }
    return true;
}

std::string formatVector(const std::vector<int>& values) {
    std::string text = "[";
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (i > 0) {
            text += ", ";
        }
        text += std::to_string(values[i]);
    }
    return text + "]";
}

// The embedding of a prompt, computed token by token with the model alone (C++ integer division).
std::vector<int> expectedEmbedding(const Model& model, const std::string& prompt, std::size_t blockSize) {
    std::vector<std::string> tokens = model.tokenizer(prompt);
    std::vector<int> sum(model.getEmbeddingSize(), 0);
    for (std::size_t t = 0; t < tokens.size(); ++t) {
        std::vector<int> vector = modelVector(model, std::vector<std::string>(1, tokens[t]), blockSize);
        for (std::size_t i = 0; i < sum.size(); ++i) {
            sum[i] += vector[i];
        }
    }
    if (!tokens.empty()) {
        for (std::size_t i = 0; i < sum.size(); ++i) {
            sum[i] /= static_cast<int>(tokens.size());
        }
    }
    return sum;
}

std::size_t ceilDiv(std::size_t a, std::size_t b) {
    return (a + b - 1) / b;
}

bool allReferencesAreZero(GPU& gpu) {
    FakeState& f = st(gpu);
    for (std::map<std::size_t, int>::const_iterator it = f.refCount.begin(); it != f.refCount.end(); ++it) {
        if (it->second != 0) {
            return false;
        }
    }
    return true;
}

// The server copies a request with clone and its GPU copy keeps the reservation of every request, for the copy too.
void moveReservation(GPU& gpu, const Request& from, const Request& to) {
    st(gpu).reserved[&to] = st(gpu).reserved[&from];
}

struct Size {
    std::size_t e;   // embedding size
    std::size_t B;   // block size
};

// e always divides B, as the PDF promises. t = B / e is 1 .. 4 here.
const Size SIZES[] = {{1, 1}, {1, 4}, {2, 2}, {2, 4}, {2, 8}, {3, 3}, {3, 6}, {4, 4}, {4, 8}, {5, 10}, {4, 12}};
const std::size_t SIZES_COUNT = sizeof(SIZES) / sizeof(SIZES[0]);

struct Script {
    const char* output;
    std::size_t max;
};

const char* PROMPTS[] = {"", "a", "a b c", "one two three four five six seven"};
const Script SCRIPTS[] = {{"", 0}, {"x", 1}, {"x y z", 2}, {"x y", 5}, {"p q r s t", 5}, {"hello", 0}};

}  // namespace

// ============================================================================== Request: what both kinds share

TEST(requests_keep_their_id_cycle_and_model) {
    Model model("gpt", 2);
    GenerativeRequest generative(7, model, 3, "a b", "x", 1);
    EmbeddingRequest embedding(8, model, 5, "a b");
    CHECK_EQ(generative.getId(), 7);
    CHECK_EQ(generative.getAdmissionCycle(), 3);
    CHECK(&generative.getModel() == &model);
    CHECK_EQ(embedding.getId(), 8);
    CHECK_EQ(embedding.getAdmissionCycle(), 5);
    CHECK(&embedding.getModel() == &model);
}

TEST(a_request_starts_with_nothing_reserved) {
    Model model("gpt", 2);
    GenerativeRequest generative(1, model, 0, "a b", "x", 1);
    EmbeddingRequest embedding(2, model, 0, "a b");
    CHECK_EQ(generative.getNeedToUnreserve(), 0u);
    CHECK_EQ(embedding.getNeedToUnreserve(), 0u);
}

TEST(requests_can_be_deleted_through_a_base_pointer) {
    Model model("gpt", 2);
    Request* generative = new GenerativeRequest(1, model, 0, "a b", "x y", 2);
    Request* embedding = new EmbeddingRequest(2, model, 0, "a b");
    delete generative;   // valgrind: no leak and no invalid free (the destructor is virtual)
    delete embedding;
}

TEST(deallocating_a_request_that_holds_nothing_does_nothing) {
    Model model("gpt", 2);
    GPU gpu(10, 4);
    GenerativeRequest generative(1, model, 0, "a b", "x", 1);
    EmbeddingRequest embedding(2, model, 0, "a b");
    generative.deallocateMemory(gpu);
    embedding.deallocateMemory(gpu);
    CHECK_NO_LOG(gpu);
    CHECK_CLEAN(gpu);
}

// ===================================================================================== GenerativeRequest

TEST(generative_cacheable_tokens_are_the_cleaned_prompt) {
    Model model("gpt", 2);
    GenerativeRequest request(1, model, 0, "Hello,  world!  42", "x", 1);
    std::vector<std::string> tokens = request.getCacheableTokens();
    CHECK_EQ(tokens.size(), 3u);
    CHECK_EQ(join(tokens), "Hello world 42");
}

TEST(generative_max_needed_memory_is_embedding_size_times_prompt_plus_max) {
    Model small("gpt", 2), big("gpt", 8);
    CHECK_EQ(GenerativeRequest(1, small, 0, "a b c", "x y", 2).getMaxNeededMemory(), 10u);   // 2 * (3 + 2)
    CHECK_EQ(GenerativeRequest(1, big, 0, "a b c", "x y", 2).getMaxNeededMemory(), 40u);     // 8 * (3 + 2)
    CHECK_EQ(GenerativeRequest(1, small, 0, "a b c", "", 0).getMaxNeededMemory(), 6u);       // no output
    CHECK_EQ(GenerativeRequest(1, small, 0, "", "x y", 4).getMaxNeededMemory(), 8u);         // empty prompt
    CHECK_EQ(GenerativeRequest(1, small, 0, "", "", 0).getMaxNeededMemory(), 0u);
}

TEST(generative_max_needed_memory_uses_the_cap_and_not_the_real_output) {
    Model model("gpt", 2);
    // the scripted output has 1 token but the cap is 5: the worst case is what counts
    CHECK_EQ(GenerativeRequest(1, model, 0, "a b", "x", 5).getMaxNeededMemory(), 14u);
    // the scripted output has 4 tokens but the cap is 1
    CHECK_EQ(GenerativeRequest(1, model, 0, "a b", "x y z w", 1).getMaxNeededMemory(), 6u);
}

TEST(generative_needed_memory_without_a_cache_is_the_max) {
    Model model("gpt", 2);
    GPU gpu(10, 4);
    GenerativeRequest request(1, model, 0, "a b c", "x y", 2);
    CHECK_EQ(request.getNeededMemory(gpu), request.getMaxNeededMemory());
}

TEST(generative_needed_memory_does_not_count_the_cached_prefix) {
    Model model("gpt", 2);
    GPU gpu(10, 4);
    setCached(gpu, 2, {50});
    GenerativeRequest request(1, model, 0, "a b c", "x y", 2);
    CHECK_EQ(request.getNeededMemory(gpu), 6u);   // 2 * (3 - 2 + 2)
    CHECK_EQ(st(gpu).lookupModelId, "gpt");        // the lookup uses the model of the request ...
    CHECK_EQ(join(st(gpu).lookupTokens), "a b c"); // ... and the prompt tokens
    CHECK_EQ(request.getMaxNeededMemory(), 10u);   // the max ignores the cache
}

TEST(generative_needed_memory_with_the_whole_prompt_cached_is_only_the_output) {
    Model model("gpt", 2);
    GPU gpu(10, 4);
    setCached(gpu, 4, {50, 51});
    GenerativeRequest request(1, model, 0, "a b c d", "x y", 2);
    CHECK_EQ(request.getNeededMemory(gpu), 4u);   // 2 * (4 - 4 + 2)
}

TEST(generative_needed_memory_depends_on_the_gpu) {
    Model model("gpt", 2);
    GPU withCache(10, 4), withoutCache(10, 4);
    setCached(withCache, 2, {50});
    GenerativeRequest request(1, model, 0, "a b c", "x y", 2);
    CHECK_EQ(request.getNeededMemory(withCache), 6u);
    CHECK_EQ(request.getNeededMemory(withoutCache), 10u);
}

TEST(generative_needed_memory_only_reads_the_gpu) {
    Model model("gpt", 2);
    GPU gpu(10, 4);
    GenerativeRequest request(1, model, 0, "a b c", "x y", 2);
    request.getNeededMemory(gpu);
    request.getMaxNeededMemory();
    CHECK_NO_LOG(gpu);
}

TEST(generative_output_is_the_scripted_tokens_cut_to_the_cap) {
    Model model("gpt", 2);
    CHECK_EQ(GenerativeRequest(1, model, 0, "q", "paris is the capital", 3).getOutput(), "paris is the");
    CHECK_EQ(GenerativeRequest(1, model, 0, "q", "paris is the capital", 4).getOutput(), "paris is the capital");
    CHECK_EQ(GenerativeRequest(1, model, 0, "q", "paris is the capital", 100).getOutput(), "paris is the capital");
    CHECK_EQ(GenerativeRequest(1, model, 0, "q", "paris is the capital", 1).getOutput(), "paris");
}

TEST(generative_output_is_empty_without_output_tokens) {
    Model model("gpt", 2);
    CHECK_EQ(GenerativeRequest(1, model, 0, "q", "", 5).getOutput(), "");
    CHECK_EQ(GenerativeRequest(1, model, 0, "q", "paris is", 0).getOutput(), "");
    CHECK_EQ(GenerativeRequest(1, model, 0, "q", " ,, -- ", 3).getOutput(), "");   // only symbols: no tokens
}

TEST(generative_output_has_single_spaces_and_no_symbols) {
    Model model("gpt", 2);
    CHECK_EQ(GenerativeRequest(1, model, 0, "q", "  a,   b!  c  ", 5).getOutput(), "a b c");
    CHECK_EQ(GenerativeRequest(1, model, 0, "q", "single", 5).getOutput(), "single");
}

TEST(generative_is_not_finished_until_every_token_is_processed) {
    Model model("gpt", 2);
    GPU gpu(10, 4);
    GenerativeRequest request(1, model, 0, "a b c", "x y", 2);   // 3 prompt + 2 output tokens
    request.reserveMemory(gpu);
    for (int step = 0; step < 5; ++step) {
        CHECK(!request.finished());
        request.act(gpu);
    }
    CHECK(request.finished());
}

TEST(generative_without_output_is_finished_after_its_prompt) {
    Model model("gpt", 2);
    GPU gpu(10, 4);
    GenerativeRequest request(1, model, 0, "a b c", "", 4);
    request.reserveMemory(gpu);
    CHECK_EQ(runToEnd(request, gpu), 3u);
}

TEST(generative_with_nothing_to_do_is_finished_at_once_and_act_does_nothing) {
    Model model("gpt", 2);
    GPU gpu(10, 4);
    GenerativeRequest request(1, model, 0, "", "", 0);
    CHECK(request.finished());
    request.act(gpu);
    CHECK_NO_LOG(gpu);
    CHECK_CLEAN(gpu);
}

TEST(generative_act_after_it_finished_does_nothing) {
    Model model("gpt", 2);
    GPU gpu(10, 4);
    GenerativeRequest request(1, model, 0, "a b", "x", 1);
    request.reserveMemory(gpu);
    runToEnd(request, gpu);
    takeLog(gpu);
    std::string output = request.getOutput();
    request.act(gpu);
    request.act(gpu);
    CHECK_NO_LOG(gpu);
    CHECK_EQ(request.getOutput(), output);
}

TEST(generative_reserve_without_a_cache_reserves_every_block) {
    Model model("gpt", 2);
    GPU gpu(10, 4);   // t = 2
    GenerativeRequest request(1, model, 0, "a b c", "x y", 2);   // 5 tokens: 3 blocks
    request.reserveMemory(gpu);
    CHECK_LOG(gpu, "reserve 3");
    CHECK_EQ(request.getNeedToUnreserve(), 3u);
    CHECK(st(gpu).lookups >= 1);   // it asks the GPU for the cached prefix
}

TEST(generative_reserve_covers_the_cap_and_not_the_real_output) {
    Model model("gpt", 2);
    GPU gpu(10, 4);
    GenerativeRequest request(1, model, 0, "a b c", "x y", 5);   // cap 5: 8 tokens, 4 blocks
    request.reserveMemory(gpu);
    CHECK_LOG(gpu, "reserve 4");
}

TEST(generative_reserve_acquires_the_cached_blocks_first_and_reserves_the_rest) {
    Model model("gpt", 2);
    GPU gpu(10, 4);
    setCached(gpu, 2, {50});
    GenerativeRequest request(1, model, 0, "a b c", "x y", 2);   // 2 * (3 - 2 + 2) = 6 integers: 2 blocks
    request.reserveMemory(gpu);
    CHECK_LOG(gpu, "acquire 50", "reserve 2");
    CHECK_EQ(request.getNeedToUnreserve(), 2u);
    CHECK_EQ(st(gpu).refCount[50], 1);
}

TEST(generative_reserve_acquires_a_chain_of_cached_blocks_in_order) {
    Model model("gpt", 2);
    GPU gpu(10, 4);
    setCached(gpu, 4, {50, 51});
    GenerativeRequest request(1, model, 0, "a b c d e", "x", 1);   // 2 * (5 - 4 + 1) = 4 integers: 1 block
    request.reserveMemory(gpu);
    CHECK_LOG(gpu, "acquire 50", "acquire 51", "reserve 1");
}

TEST(generative_reserve_with_everything_cached_and_no_output_reserves_nothing) {
    Model model("gpt", 2);
    GPU gpu(10, 4);
    setCached(gpu, 4, {50, 51});
    GenerativeRequest request(1, model, 0, "a b c d", "", 0);
    request.reserveMemory(gpu);
    CHECK_LOG(gpu, "acquire 50", "acquire 51");   // no reserve call at all, not even reserve 0
    CHECK_EQ(request.getNeedToUnreserve(), 0u);
    CHECK(request.finished());                    // the whole prompt is the cached prefix
    request.act(gpu);
    CHECK_NO_LOG(gpu);
    request.deallocateMemory(gpu);
    CHECK_LOG(gpu, "release 50", "release 51");   // no unreserve call at all
    CHECK(allReferencesAreZero(gpu));
    CHECK_CLEAN(gpu);
}

TEST(generative_act_follows_the_example_of_the_pdf) {
    Model model("gpt", 2);
    GPU gpu(10, 4);   // t = 2
    GenerativeRequest request(1, model, 0, "a b c", "x y", 2);
    request.reserveMemory(gpu);
    takeLog(gpu);

    request.act(gpu);   // a: first token of the first block
    CHECK_LOG(gpu, "allocate 0", "addMemoryBlock generative 0");
    request.act(gpu);   // b: the first block is full, it gets its key
    CHECK_LOG(gpu, "key 0 [a b] gpt");
    request.act(gpu);   // c: first token of the second block
    CHECK_LOG(gpu, "allocate 1", "addMemoryBlock generative 1");
    request.act(gpu);   // x: an output token, the second block is full
    CHECK_LOG(gpu, "key 1 [a b c x] gpt");
    request.act(gpu);   // y: first token of the third block, which is never full
    CHECK_LOG(gpu, "allocate 2", "addMemoryBlock generative 2");

    CHECK(request.finished());
    CHECK_EQ(request.getOutput(), "x y");
    CHECK_EQ(request.getNeedToUnreserve(), 0u);
    CHECK(generativeBlocksAreRight(gpu, model, {"a", "b", "c", "x", "y"}, 0));
    CHECK_CLEAN(gpu);
}

TEST(generative_act_uses_one_reserved_block_for_every_new_block) {
    Model model("gpt", 2);
    GPU gpu(10, 4);
    GenerativeRequest request(1, model, 0, "a b c", "x y", 2);
    request.reserveMemory(gpu);
    const std::size_t expected[] = {2, 2, 1, 1, 0};   // after each act
    for (int step = 0; step < 5; ++step) {
        request.act(gpu);
        CHECK_EQ(request.getNeedToUnreserve(), expected[step]);
        CHECK_EQ(st(gpu).reserved[&request], expected[step]);   // the GPU and the request agree
    }
    CHECK_CLEAN(gpu);
}

TEST(generative_act_skips_the_cached_prefix) {
    Model model("gpt", 2);
    GPU gpu(10, 4);
    setCached(gpu, 2, {50});   // the tokens a b are in slot 50
    GenerativeRequest request(1, model, 0, "a b c", "x y", 2);
    request.reserveMemory(gpu);
    CHECK_EQ(runToEnd(request, gpu), 3u);   // only c, x and y are computed
    CHECK_LOG(gpu, "acquire 50", "reserve 2",
              "allocate 0", "addMemoryBlock generative 0", "key 0 [a b c x] gpt",
              "allocate 1", "addMemoryBlock generative 1");
    CHECK(generativeBlocksAreRight(gpu, model, {"a", "b", "c", "x", "y"}, 2));
    CHECK(st(gpu).blocks[50] == std::vector<int>(4, 0));   // the cached block is never written
    CHECK_CLEAN(gpu);
}

TEST(generative_act_with_one_token_per_block_gives_every_block_a_key) {
    Model model("gpt", 4);
    GPU gpu(10, 4);   // t = 1
    GenerativeRequest request(1, model, 0, "a b", "x", 1);
    request.reserveMemory(gpu);
    runToEnd(request, gpu);
    CHECK_LOG(gpu, "reserve 3",
              "allocate 0", "addMemoryBlock generative 0", "key 0 [a] gpt",
              "allocate 1", "addMemoryBlock generative 1", "key 1 [a b] gpt",
              "allocate 2", "addMemoryBlock generative 2", "key 2 [a b x] gpt");
    CHECK(generativeBlocksAreRight(gpu, model, {"a", "b", "x"}, 0));
    CHECK_CLEAN(gpu);
}

TEST(generative_act_with_three_tokens_per_block) {
    Model model("gpt", 2);
    GPU gpu(10, 6);   // t = 3
    GenerativeRequest request(1, model, 0, "a b c d", "x y", 2);   // 6 tokens: 2 full blocks
    request.reserveMemory(gpu);
    runToEnd(request, gpu);
    CHECK_LOG(gpu, "reserve 2",
              "allocate 0", "addMemoryBlock generative 0", "key 0 [a b c] gpt",
              "allocate 1", "addMemoryBlock generative 1", "key 1 [a b c d x y] gpt");
    CHECK(generativeBlocksAreRight(gpu, model, {"a", "b", "c", "d", "x", "y"}, 0));
    CHECK_CLEAN(gpu);
}

TEST(generative_blocks_hold_the_vectors_the_model_writes) {
    Model model("gpt", 2);
    GPU gpu(20, 8);   // t = 4
    GenerativeRequest request(1, model, 0, "one two three four five six", "seven eight nine", 3);
    request.reserveMemory(gpu);
    runToEnd(request, gpu);
    CHECK(generativeBlocksAreRight(gpu, model, {"one", "two", "three", "four", "five", "six", "seven", "eight", "nine"}, 0));
    CHECK_CLEAN(gpu);
}

TEST(generative_gives_back_the_part_of_the_reservation_it_did_not_use) {
    Model model("gpt", 2);
    GPU gpu(10, 4);
    GenerativeRequest request(1, model, 0, "a b c", "x y", 5);   // reserves 4 blocks, 3 are needed
    request.reserveMemory(gpu);
    runToEnd(request, gpu);
    CHECK_EQ(request.getNeedToUnreserve(), 1u);
    takeLog(gpu);
    request.deallocateMemory(gpu);
    CHECK_LOG(gpu, "release 0", "release 1", "release 2", "unreserve 1");   // only the unused block
    CHECK_EQ(request.getNeedToUnreserve(), 0u);
    CHECK_EQ(st(gpu).reserved[&request], 0u);
    CHECK(allReferencesAreZero(gpu));
    CHECK_CLEAN(gpu);
}

TEST(generative_deallocate_releases_the_cached_blocks_too_and_does_not_unreserve_when_all_is_used) {
    Model model("gpt", 2);
    GPU gpu(10, 4);
    setCached(gpu, 2, {50});
    GenerativeRequest request(1, model, 0, "a b c", "x y", 2);
    request.reserveMemory(gpu);
    runToEnd(request, gpu);
    takeLog(gpu);
    request.deallocateMemory(gpu);
    CHECK_LOG(gpu, "release 50", "release 0", "release 1");   // held blocks in order, and no unreserve call
    CHECK(allReferencesAreZero(gpu));
    CHECK_CLEAN(gpu);
}

TEST(generative_deallocate_in_the_middle_of_a_run_returns_everything) {
    Model model("gpt", 2);
    GPU gpu(10, 4);
    GenerativeRequest request(1, model, 0, "a b c d e f", "x y", 2);   // 8 tokens: 4 blocks
    request.reserveMemory(gpu);
    request.act(gpu);
    request.act(gpu);
    request.act(gpu);   // 3 tokens: 2 blocks created, 2 still reserved
    takeLog(gpu);
    request.deallocateMemory(gpu);
    CHECK_LOG(gpu, "release 0", "release 1", "unreserve 2");
    CHECK_EQ(st(gpu).reserved[&request], 0u);
    CHECK(allReferencesAreZero(gpu));
    CHECK_CLEAN(gpu);
}

TEST(generative_deallocate_twice_does_nothing_the_second_time) {
    Model model("gpt", 2);
    GPU gpu(10, 4);
    GenerativeRequest request(1, model, 0, "a b c", "x y", 5);
    request.reserveMemory(gpu);
    runToEnd(request, gpu);
    request.deallocateMemory(gpu);
    takeLog(gpu);
    request.deallocateMemory(gpu);
    CHECK_NO_LOG(gpu);
    CHECK_CLEAN(gpu);
}

TEST(generative_allocate_one_block_calls_back_the_generative_overload) {
    Model model("gpt", 2);
    GPU gpu(10, 4);
    GenerativeRequest request(1, model, 0, "a", "", 0);
    request.allocateOneBlock(gpu, 9);
    CHECK_LOG(gpu, "addMemoryBlock generative 9");
}

TEST(generative_full_runs_are_consistent_for_many_sizes_prompts_and_outputs) {
    for (std::size_t s = 0; s < SIZES_COUNT; ++s) {
        for (std::size_t p = 0; p < sizeof(PROMPTS) / sizeof(PROMPTS[0]); ++p) {
            for (std::size_t o = 0; o < sizeof(SCRIPTS) / sizeof(SCRIPTS[0]); ++o) {
                std::size_t e = SIZES[s].e, B = SIZES[s].B, t = B / e;
                std::string context = "e=" + num(e) + " B=" + num(B) + " prompt='" + PROMPTS[p] + "' output='" +
                                      SCRIPTS[o].output + "' max=" + num(SCRIPTS[o].max);
                Model model("gpt", e);
                GPU gpu(100, B);
                GenerativeRequest request(1, model, 0, PROMPTS[p], SCRIPTS[o].output, SCRIPTS[o].max);

                std::vector<std::string> prompt = model.tokenizer(PROMPTS[p]);
                std::vector<std::string> output = model.tokenizer(SCRIPTS[o].output);
                if (output.size() > SCRIPTS[o].max) {
                    output.resize(SCRIPTS[o].max);
                }
                std::vector<std::string> sequence = prompt;
                sequence.insert(sequence.end(), output.begin(), output.end());

                request.reserveMemory(gpu);
                std::size_t reservedAtStart = request.getNeedToUnreserve();
                CASE_CHECK(reservedAtStart == ceilDiv(prompt.size() + SCRIPTS[o].max, t), context);
                CASE_CHECK(st(gpu).reserved[&request] == reservedAtStart, context);

                std::size_t steps = runToEnd(request, gpu);
                CASE_CHECK(steps == sequence.size(), context);
                CASE_CHECK(request.finished(), context);
                CASE_CHECK(st(gpu).allocated.size() == ceilDiv(sequence.size(), t), context);
                CASE_CHECK(request.getNeedToUnreserve() == reservedAtStart - st(gpu).allocated.size(), context);
                CASE_CHECK(st(gpu).reserved[&request] == request.getNeedToUnreserve(), context);
                CASE_CHECK(request.getOutput() == join(output), context);
                CASE_CHECK(generativeBlocksAreRight(gpu, model, sequence, 0), context);

                request.deallocateMemory(gpu);
                CASE_CHECK(st(gpu).reserved[&request] == 0, context);
                CASE_CHECK(allReferencesAreZero(gpu), context);
                CASE_CHECK(st(gpu).violations == 0, context);
            }
        }
    }
}

TEST(generative_full_runs_with_a_cached_prefix_are_consistent) {
    for (std::size_t s = 0; s < SIZES_COUNT; ++s) {
        std::size_t e = SIZES[s].e, B = SIZES[s].B, t = B / e;
        for (std::size_t blocks = 1; blocks <= 2; ++blocks) {
            std::size_t h = blocks * t;   // the cached prefix is always whole blocks
            std::vector<std::string> promptTokens;
            for (std::size_t i = 0; i < h + 2; ++i) {
                promptTokens.push_back("w" + num(i));
            }
            std::string prompt = join(promptTokens);
            std::string context = "e=" + num(e) + " B=" + num(B) + " cached blocks=" + num(blocks);
            Model model("gpt", e);
            GPU gpu(100, B);
            std::vector<std::size_t> slots;
            for (std::size_t i = 0; i < blocks; ++i) {
                slots.push_back(50 + i);
            }
            setCached(gpu, h, slots);
            GenerativeRequest request(1, model, 0, prompt, "x y", 2);
            request.reserveMemory(gpu);
            std::size_t steps = runToEnd(request, gpu);
            std::vector<std::string> sequence = promptTokens;
            sequence.push_back("x");
            sequence.push_back("y");
            CASE_CHECK(steps == sequence.size() - h, context);
            CASE_CHECK(st(gpu).allocated.size() == ceilDiv(sequence.size() - h, t), context);
            CASE_CHECK(request.getNeedToUnreserve() == 0, context);
            CASE_CHECK(generativeBlocksAreRight(gpu, model, sequence, h), context);
            request.deallocateMemory(gpu);
            CASE_CHECK(allReferencesAreZero(gpu), context);
            CASE_CHECK(st(gpu).reserved[&request] == 0, context);
            CASE_CHECK(st(gpu).violations == 0, context);
        }
    }
}

// ------------------------------------------------------------------------------------------ generative clone

TEST(generative_clone_refers_to_the_given_model) {
    Model model("gpt", 2), copy("gpt", 2);
    GenerativeRequest request(7, model, 3, "a b c", "x y", 2);
    std::unique_ptr<Request> clone(request.clone(copy));
    CHECK(&clone->getModel() == &copy);
    CHECK(&request.getModel() == &model);
    CHECK_EQ(clone->getId(), 7);
    CHECK_EQ(clone->getAdmissionCycle(), 3);
}

TEST(generative_clone_has_the_same_concrete_type) {
    Model model("gpt", 2), copy("gpt", 2);
    GenerativeRequest request(1, model, 0, "a b c", "x y", 2);
    std::unique_ptr<Request> clone(request.clone(copy));
    CHECK(dynamic_cast<GenerativeRequest*>(clone.get()) != nullptr);
    CHECK(dynamic_cast<EmbeddingRequest*>(clone.get()) == nullptr);
    CHECK_EQ(clone->getOutput(), "x y");
}

TEST(generative_clone_of_a_new_request_matches_the_original) {
    Model model("gpt", 2), copy("gpt", 2);
    GPU gpu(10, 4);
    GenerativeRequest request(1, model, 0, "a b c", "x y", 5);
    std::unique_ptr<Request> clone(request.clone(copy));
    CHECK_EQ(clone->getMaxNeededMemory(), request.getMaxNeededMemory());
    CHECK_EQ(clone->getNeededMemory(gpu), request.getNeededMemory(gpu));
    CHECK_EQ(clone->getOutput(), request.getOutput());
    CHECK_EQ(clone->finished(), request.finished());
    CHECK_EQ(join(clone->getCacheableTokens()), join(request.getCacheableTokens()));
}

TEST(generative_clone_in_the_middle_of_a_run_finishes_like_the_original) {
    Model model("gpt", 2), copy("gpt", 2);

    GPU reference(20, 4);   // an uninterrupted run, to compare with
    GenerativeRequest whole(1, model, 0, "a b c d", "x y z", 3);
    whole.reserveMemory(reference);
    runToEnd(whole, reference);
    std::vector<std::string> wholeLog = takeLog(reference);

    GPU gpu(20, 4);   // the same request, copied after three acts
    GenerativeRequest original(1, model, 0, "a b c d", "x y z", 3);
    original.reserveMemory(gpu);
    original.act(gpu);
    original.act(gpu);
    original.act(gpu);
    std::size_t unreservedBefore = original.getNeedToUnreserve();
    std::unique_ptr<Request> clone(original.clone(copy));
    moveReservation(gpu, original, *clone);   // what the copy of the GPU does for the copy of the request
    CHECK_EQ(clone->getNeedToUnreserve(), unreservedBefore);

    runToEnd(*clone, gpu);
    CHECK(takeLog(gpu) == wholeLog);   // the clone makes exactly the same calls as an uninterrupted request
    CHECK_EQ(clone->getOutput(), whole.getOutput());
    CHECK(generativeBlocksAreRight(gpu, model, {"a", "b", "c", "d", "x", "y", "z"}, 0));
    CHECK_CLEAN(gpu);

    CHECK(!original.finished());   // running the clone did not move the original
    CHECK_EQ(original.getNeedToUnreserve(), unreservedBefore);
}

TEST(generative_clone_releases_the_blocks_of_the_original_when_it_is_deallocated) {
    Model model("gpt", 2), copy("gpt", 2);
    GPU gpu(20, 4);
    setCached(gpu, 2, {50});
    GenerativeRequest original(1, model, 0, "a b c", "x y", 5);
    original.reserveMemory(gpu);
    original.act(gpu);
    std::unique_ptr<Request> clone(original.clone(copy));
    moveReservation(gpu, original, *clone);
    takeLog(gpu);
    clone->deallocateMemory(gpu);   // the clone holds the same slots as the original: the cached one and one new
    // it reserved 3 blocks (2 * (3 - 2 + 5) = 12 integers) and created 1, so 2 are left to give back
    CHECK_LOG(gpu, "release 50", "release 0", "unreserve 2");
}

TEST(generative_clone_of_a_clone_works) {
    Model model("gpt", 2), copy("gpt", 2), copyOfCopy("gpt", 2);
    GenerativeRequest request(1, model, 0, "a b c", "x y", 2);
    std::unique_ptr<Request> first(request.clone(copy));
    std::unique_ptr<Request> second(first->clone(copyOfCopy));
    CHECK(&second->getModel() == &copyOfCopy);
    CHECK_EQ(second->getOutput(), "x y");
}

// ====================================================================================== EmbeddingRequest

TEST(embedding_needs_two_vectors_of_memory_whatever_the_prompt) {
    Model small("e5", 2), big("e5", 7);
    GPU gpu(10, 14);
    CHECK_EQ(EmbeddingRequest(1, small, 0, "a").getMaxNeededMemory(), 4u);
    CHECK_EQ(EmbeddingRequest(1, small, 0, "a b c d e f g h").getMaxNeededMemory(), 4u);
    CHECK_EQ(EmbeddingRequest(1, small, 0, "").getMaxNeededMemory(), 4u);
    CHECK_EQ(EmbeddingRequest(1, big, 0, "a b c").getMaxNeededMemory(), 14u);
    CHECK_EQ(EmbeddingRequest(1, big, 0, "a b c").getNeededMemory(gpu), 14u);
}

TEST(embedding_ignores_the_cache) {
    Model model("e5", 2);
    GPU gpu(10, 4);
    setCached(gpu, 2, {50});
    EmbeddingRequest request(1, model, 0, "a b c");
    CHECK_EQ(request.getNeededMemory(gpu), 4u);   // nothing of a cached prefix is used
    CHECK(request.getCacheableTokens().empty());
    request.reserveMemory(gpu);
    CHECK_EQ(st(gpu).lookups, 0);                 // it never looks in the cache
}

TEST(embedding_reserve_reserves_the_blocks_of_the_workspace) {
    GPU gpu(20, 4);
    Model onePerBlock("e5", 4), halfBlock("e5", 2);   // 2e = 8 integers: 2 blocks; 2e = 4 integers: 1 block
    EmbeddingRequest a(1, onePerBlock, 0, "x y z");
    a.reserveMemory(gpu);
    CHECK_LOG(gpu, "reserve 2");
    CHECK_EQ(a.getNeedToUnreserve(), 2u);
    EmbeddingRequest b(2, halfBlock, 0, "x y z");
    b.reserveMemory(gpu);
    CHECK_LOG(gpu, "reserve 1");
    CHECK_EQ(b.getNeedToUnreserve(), 1u);
    GPU wide(20, 8);
    Model tiny("e5", 1);   // 2e = 2 integers in a block of 8: 1 block
    EmbeddingRequest c(3, tiny, 0, "x y z");
    c.reserveMemory(wide);
    CHECK_LOG(wide, "reserve 1");
}

TEST(embedding_act_creates_the_workspace_once_and_then_only_computes) {
    Model model("e5", 2);
    GPU gpu(10, 4);   // the workspace is one block
    EmbeddingRequest request(1, model, 0, "a b c");
    request.reserveMemory(gpu);
    takeLog(gpu);
    request.act(gpu);
    CHECK_LOG(gpu, "allocate 0", "addMemoryBlock embedding 0");
    request.act(gpu);
    request.act(gpu);
    CHECK_NO_LOG(gpu);   // no more blocks, and no keys: a workspace is never cached
    CHECK(request.finished());
    CHECK_EQ(request.getNeedToUnreserve(), 0u);
    CHECK_CLEAN(gpu);
}

TEST(embedding_act_creates_both_workspace_blocks_when_a_vector_fills_a_block) {
    Model model("e5", 4);
    GPU gpu(10, 4);   // t = 1: the sum is in the first block and the token in the second
    EmbeddingRequest request(1, model, 0, "a b");
    request.reserveMemory(gpu);
    takeLog(gpu);
    request.act(gpu);
    CHECK_LOG(gpu, "allocate 0", "addMemoryBlock embedding 0", "allocate 1", "addMemoryBlock embedding 1");
    request.act(gpu);
    CHECK_NO_LOG(gpu);
    CHECK_CLEAN(gpu);
}

TEST(embedding_keeps_the_running_sum_in_the_workspace) {
    Model model("e5", 2);
    GPU gpu(10, 8);   // t = 4: the sum is at offsets 0 and 1, the token vector at 2 and 3
    EmbeddingRequest request(1, model, 0, "alpha beta");
    request.reserveMemory(gpu);
    std::vector<int> alpha = modelVector(model, std::vector<std::string>(1, "alpha"), 8);
    std::vector<int> beta = modelVector(model, std::vector<std::string>(1, "beta"), 8);

    request.act(gpu);   // after alpha
    const std::vector<int>& block = st(gpu).blocks[0];
    CHECK(block[0] == alpha[0] && block[1] == alpha[1]);   // the sum
    CHECK(block[2] == alpha[0] && block[3] == alpha[1]);   // the vector of the current token
    request.act(gpu);   // after beta
    CHECK(block[0] == alpha[0] + beta[0] && block[1] == alpha[1] + beta[1]);
    CHECK(block[2] == beta[0] && block[3] == beta[1]);
    CHECK_CLEAN(gpu);
}

TEST(embedding_output_is_the_mean_of_the_token_vectors) {
    Model model("e5", 4);
    GPU gpu(10, 8);
    EmbeddingRequest request(1, model, 0, "the dog barked loudly");
    request.reserveMemory(gpu);
    CHECK_EQ(runToEnd(request, gpu), 4u);
    CHECK_EQ(request.getOutput(), formatVector(expectedEmbedding(model, "the dog barked loudly", 8)));
    CHECK_CLEAN(gpu);
}

TEST(embedding_of_one_token_is_the_vector_of_that_token) {
    Model model("e5", 3);
    GPU gpu(10, 6);
    EmbeddingRequest request(1, model, 0, "hello");
    request.reserveMemory(gpu);
    runToEnd(request, gpu);
    CHECK_EQ(request.getOutput(), formatVector(modelVector(model, std::vector<std::string>(1, "hello"), 6)));
}

TEST(embedding_of_a_repeated_token_is_the_vector_of_that_token) {
    Model model("e5", 3);
    GPU gpu(10, 6);
    EmbeddingRequest request(1, model, 0, "same same same same");   // 4 * v / 4 = v
    request.reserveMemory(gpu);
    runToEnd(request, gpu);
    CHECK_EQ(request.getOutput(), formatVector(modelVector(model, std::vector<std::string>(1, "same"), 6)));
}

TEST(embedding_mean_uses_truncating_integer_division_also_for_negative_sums) {
    Model model("e5", 4);
    bool sawNegative = false, sawOddDivision = false;
    for (int i = 0; i < 40; ++i) {
        std::string prompt = "w" + std::to_string(i) + " v" + std::to_string(i) + " u" + std::to_string(i);   // 3 tokens
        GPU gpu(10, 8);
        EmbeddingRequest request(1, model, 0, prompt);
        request.reserveMemory(gpu);
        runToEnd(request, gpu);
        std::vector<int> expected = expectedEmbedding(model, prompt, 8);
        CASE_CHECK(request.getOutput() == formatVector(expected), prompt);
        for (std::size_t k = 0; k < expected.size(); ++k) {
            sawNegative = sawNegative || expected[k] < 0;
        }
        // the sum is not always a multiple of 3, so the truncation of the division really happens
        std::vector<std::string> tokens = model.tokenizer(prompt);
        for (std::size_t k = 0; k < model.getEmbeddingSize(); ++k) {
            int sum = 0;
            for (std::size_t t = 0; t < tokens.size(); ++t) {
                sum += modelVector(model, std::vector<std::string>(1, tokens[t]), 8)[k];
            }
            sawOddDivision = sawOddDivision || sum % 3 != 0;
        }
    }
    CHECK(sawNegative);        // the test really covers negative numbers
    CHECK(sawOddDivision);     // ... and divisions that are not exact
}

TEST(embedding_output_format_is_a_bracketed_list_with_comma_and_space) {
    Model model("e5", 5);
    GPU gpu(10, 10);
    EmbeddingRequest request(1, model, 0, "a b");
    request.reserveMemory(gpu);
    runToEnd(request, gpu);
    std::string output = request.getOutput();
    CHECK(output.size() > 2 && output[0] == '[' && output[output.size() - 1] == ']');
    std::size_t separators = 0;
    for (std::size_t pos = output.find(", "); pos != std::string::npos; pos = output.find(", ", pos + 1)) {
        ++separators;
    }
    CHECK_EQ(separators, 4u);   // 5 numbers
}

TEST(embedding_is_not_finished_until_every_token_is_added) {
    Model model("e5", 2);
    GPU gpu(10, 4);
    EmbeddingRequest request(1, model, 0, "a b c d");
    request.reserveMemory(gpu);
    for (int step = 0; step < 4; ++step) {
        CHECK(!request.finished());
        request.act(gpu);
    }
    CHECK(request.finished());
}

TEST(embedding_act_after_it_finished_does_nothing) {
    Model model("e5", 2);
    GPU gpu(10, 4);
    EmbeddingRequest request(1, model, 0, "a b");
    request.reserveMemory(gpu);
    runToEnd(request, gpu);
    takeLog(gpu);
    std::string output = request.getOutput();
    request.act(gpu);
    request.act(gpu);
    CHECK_NO_LOG(gpu);
    CHECK_EQ(request.getOutput(), output);   // the mean is not divided again
    CHECK_CLEAN(gpu);
}

TEST(embedding_with_an_empty_prompt_is_zeros_and_gives_back_its_whole_reservation) {
    Model model("e5", 4);
    GPU gpu(10, 4);   // the workspace would be 2 blocks
    EmbeddingRequest request(1, model, 0, "");
    CHECK(request.finished());
    request.reserveMemory(gpu);
    request.act(gpu);   // nothing to do: no workspace is created
    CHECK_LOG(gpu, "reserve 2");
    CHECK_EQ(request.getOutput(), "[0, 0, 0, 0]");
    request.deallocateMemory(gpu);
    CHECK_LOG(gpu, "unreserve 2");
    CHECK_EQ(st(gpu).reserved[&request], 0u);
    CHECK_CLEAN(gpu);
}

TEST(embedding_with_symbols_only_is_like_an_empty_prompt) {
    Model model("e5", 2);
    GPU gpu(10, 4);
    EmbeddingRequest request(1, model, 0, " -- ,, ");
    CHECK(request.finished());
    CHECK_EQ(request.getOutput(), "[0, 0]");
}

TEST(embedding_deallocate_releases_the_workspace_and_does_not_unreserve_when_all_is_used) {
    Model model("e5", 4);
    GPU gpu(10, 4);
    EmbeddingRequest request(1, model, 0, "a b c");
    request.reserveMemory(gpu);
    runToEnd(request, gpu);
    takeLog(gpu);
    request.deallocateMemory(gpu);
    CHECK_LOG(gpu, "release 0", "release 1");   // both blocks of the workspace, and no unreserve call
    CHECK(allReferencesAreZero(gpu));
    CHECK_EQ(request.getOutput(), formatVector(expectedEmbedding(model, "a b c", 4)));   // the result survives
    CHECK_CLEAN(gpu);
}

TEST(embedding_deallocate_twice_does_nothing_the_second_time) {
    Model model("e5", 2);
    GPU gpu(10, 4);
    EmbeddingRequest request(1, model, 0, "a b");
    request.reserveMemory(gpu);
    runToEnd(request, gpu);
    request.deallocateMemory(gpu);
    takeLog(gpu);
    request.deallocateMemory(gpu);
    CHECK_NO_LOG(gpu);
}

TEST(embedding_allocate_one_block_calls_back_the_embedding_overload) {
    Model model("e5", 2);
    GPU gpu(10, 4);
    EmbeddingRequest request(1, model, 0, "a");
    request.allocateOneBlock(gpu, 9);
    CHECK_LOG(gpu, "addMemoryBlock embedding 9");
}

TEST(embedding_full_runs_are_consistent_for_many_sizes_and_prompt_lengths) {
    for (std::size_t s = 0; s < SIZES_COUNT; ++s) {
        for (std::size_t n = 0; n <= 6; ++n) {
            std::size_t e = SIZES[s].e, B = SIZES[s].B;
            std::vector<std::string> words;
            for (std::size_t i = 0; i < n; ++i) {
                words.push_back("tok" + num(i * 7 + s));
            }
            std::string prompt = join(words);
            std::string context = "e=" + num(e) + " B=" + num(B) + " tokens=" + num(n);
            Model model("e5", e);
            GPU gpu(100, B);
            EmbeddingRequest request(1, model, 0, prompt);
            request.reserveMemory(gpu);
            std::size_t workspaceBlocks = ceilDiv(2 * e, B);
            CASE_CHECK(request.getNeedToUnreserve() == workspaceBlocks, context);

            std::size_t steps = runToEnd(request, gpu);
            CASE_CHECK(steps == n, context);
            CASE_CHECK(request.finished(), context);
            CASE_CHECK(st(gpu).allocated.size() == (n == 0 ? 0 : workspaceBlocks), context);
            CASE_CHECK(request.getNeedToUnreserve() == (n == 0 ? workspaceBlocks : 0), context);
            CASE_CHECK(request.getOutput() == formatVector(expectedEmbedding(model, prompt, B)), context);

            request.deallocateMemory(gpu);
            CASE_CHECK(st(gpu).reserved[&request] == 0, context);
            CASE_CHECK(allReferencesAreZero(gpu), context);
            CASE_CHECK(st(gpu).violations == 0, context);
        }
    }
}

// ------------------------------------------------------------------------------------------ embedding clone

TEST(embedding_clone_refers_to_the_given_model_and_has_the_same_type) {
    Model model("e5", 2), copy("e5", 2);
    EmbeddingRequest request(4, model, 2, "a b c");
    std::unique_ptr<Request> clone(request.clone(copy));
    CHECK(&clone->getModel() == &copy);
    CHECK(&request.getModel() == &model);
    CHECK(dynamic_cast<EmbeddingRequest*>(clone.get()) != nullptr);
    CHECK(dynamic_cast<GenerativeRequest*>(clone.get()) == nullptr);
    CHECK_EQ(clone->getId(), 4);
    CHECK_EQ(clone->getAdmissionCycle(), 2);
    CHECK_EQ(clone->getMaxNeededMemory(), request.getMaxNeededMemory());
}

TEST(embedding_clone_in_the_middle_of_a_run_finishes_like_the_original) {
    Model model("e5", 4), copy("e5", 4);
    const char* prompt = "the dog barked loudly at night";

    GPU reference(20, 8);   // an uninterrupted run, to compare with
    EmbeddingRequest whole(1, model, 0, prompt);
    whole.reserveMemory(reference);
    runToEnd(whole, reference);
    std::vector<std::string> wholeLog = takeLog(reference);

    GPU gpu(20, 8);   // the same request, copied after two acts: the sum is in the GPU, so it comes along
    EmbeddingRequest original(1, model, 0, prompt);
    original.reserveMemory(gpu);
    original.act(gpu);
    original.act(gpu);
    std::unique_ptr<Request> clone(original.clone(copy));
    moveReservation(gpu, original, *clone);

    runToEnd(*clone, gpu);
    CHECK(takeLog(gpu) == wholeLog);   // the same calls as an uninterrupted request: it does not allocate again
    CHECK_EQ(clone->getOutput(), whole.getOutput());
    CHECK_EQ(clone->getOutput(), formatVector(expectedEmbedding(model, prompt, 8)));
    CHECK_CLEAN(gpu);
    CHECK(!original.finished());       // running the clone did not move the original
}

TEST(embedding_clone_in_the_middle_of_a_run_with_two_workspace_blocks) {
    Model model("e5", 4), copy("e5", 4);
    GPU gpu(20, 4);   // t = 1: the workspace is 2 blocks
    EmbeddingRequest original(1, model, 0, "a b c");
    original.reserveMemory(gpu);
    original.act(gpu);
    std::unique_ptr<Request> clone(original.clone(copy));
    moveReservation(gpu, original, *clone);
    takeLog(gpu);
    runToEnd(*clone, gpu);
    CHECK_NO_LOG(gpu);   // the 2 blocks already exist: no new allocation
    CHECK_EQ(clone->getOutput(), formatVector(expectedEmbedding(model, "a b c", 4)));
    clone->deallocateMemory(gpu);
    CHECK_LOG(gpu, "release 0", "release 1");
    CHECK_CLEAN(gpu);
}

int main() {
    return mini::runAll();
}
