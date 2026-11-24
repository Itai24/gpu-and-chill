// Tests for the scheduling policies (PDF section 4.4.6). Written before the implementation (TDD).
//
// These tests do not compile until ArrivalOrderPolicy, ShortestJobPolicy and LongestPrefixPolicy declare and
// define choose() and clone() (today the three classes are empty, so they are abstract). They also use the real
// GPU (src/GPU.cpp) for the cache of the longestPrefix policy.
//
// What a policy does: choose(eligible, gpus) returns a PERMUTATION of the indices 0 .. eligible.size()-1: the
// index of the request to examine first comes first. It never changes anything. Ties are always broken by the
// lower request id, so the order is fully determined.
//   arrivalOrder   lower admission cycle first
//   shortestJob    fewer blocks first, blocks = getBlocksForMemory(getMaxNeededMemory())
//   longestPrefix  longer cached prefix first, h = the longest cached prefix of the prompt on any GPU right now
//                  (0 for an embedding request)
#include <algorithm>
#include <cstddef>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "GPU.h"
#include "Model.h"
#include "Request.h"
#include "SchedulingPolicy.h"
#include "mini_test.h"

namespace {

typedef std::vector<std::string> Tokens;
typedef std::vector<int> Order;

Tokens toks(const std::string& text) {
    Tokens tokens;
    std::string word;
    for (std::size_t i = 0; i <= text.size(); ++i) {
        if (i == text.size() || text[i] == ' ') {
            if (!word.empty()) {
                tokens.push_back(word);
            }
            word.clear();
        } else {
            word += text[i];
        }
    }
    return tokens;
}

std::string show(const Order& order) {
    std::string text = "[";
    for (std::size_t i = 0; i < order.size(); ++i) {
        text += (i ? " " : "") + std::to_string(order[i]);
    }
    return text + "]";
}

// the ids of the requests in the order a policy chose
std::string ids(const Order& order, const std::vector<const Request*>& eligible) {
    std::string text = "[";
    for (std::size_t i = 0; i < order.size(); ++i) {
        text += (i ? " " : "") + std::to_string(eligible[order[i]]->getId());
    }
    return text + "]";
}

// A request pool that owns the requests and gives out non-owning pointers, like the server does.
struct Pool {
    std::vector<std::unique_ptr<Request> > owned;
    std::vector<const Request*> eligible;

    void add(Request* request) {
        owned.push_back(std::unique_ptr<Request>(request));
        eligible.push_back(request);
    }
};

// A cached idle block in the GPU: a request wrote it, it has its key, and the request released it.
void cache(GPU& gpu, const Request& owner, const std::string& prefix, const std::string& modelId) {
    gpu.reserve(1, owner);
    std::size_t slot = gpu.allocateBlock(owner);
    gpu.assignPrefixToBlock(slot, toks(prefix), modelId);
    gpu.release(slot);
}

// A permutation has every index from 0 to n-1 exactly once.
bool isPermutation(const Order& order, std::size_t n) {
    if (order.size() != n) {
        return false;
    }
    std::vector<bool> seen(n, false);
    for (std::size_t i = 0; i < order.size(); ++i) {
        if (order[i] < 0 || static_cast<std::size_t>(order[i]) >= n || seen[order[i]]) {
            return false;
        }
        seen[order[i]] = true;
    }
    return true;
}

std::vector<GPU> oneGpu(std::size_t blocks = 40, std::size_t blockSize = 4) {
    std::vector<GPU> gpus;
    gpus.push_back(GPU(blocks, blockSize));
    return gpus;
}

// ----- the example of the PDF (printed pages 14 and 15): one token per block, so blockSize == embeddingSize -----
//   id  model  prompt             maxOutputTokens  blocks  h
//   3   llama  a dog              3                5       0
//   4   e5     hi                 -                2       0
//   5   llama  the cat ran       1                4       2
//   6   llama  the cat sat down   4                8       3
// The GPU holds the KV blocks of llama with the keys "the", "the cat" and "the cat sat".
struct PdfExample {
    Model llama, e5;
    std::vector<GPU> gpus;
    Pool pool;   // in the order 3, 4, 5, 6

    PdfExample() : llama("llama", 4), e5("e5", 4), gpus(oneGpu(20, 4)), pool() {
        pool.add(new GenerativeRequest(3, llama, 0, "a dog", "x y z", 3));
        pool.add(new EmbeddingRequest(4, e5, 0, "hi"));
        pool.add(new GenerativeRequest(5, llama, 0, "the cat ran", "x", 1));
        pool.add(new GenerativeRequest(6, llama, 0, "the cat sat down", "a b c d", 4));
        cache(gpus[0], *pool.owned[0], "the", "llama");
        cache(gpus[0], *pool.owned[0], "the cat", "llama");
        cache(gpus[0], *pool.owned[0], "the cat sat", "llama");
    }
};

}  // namespace

// ============================================================================================ common rules

TEST(the_example_of_the_pdf_has_the_block_counts_and_prefixes_of_the_table) {
    PdfExample example;
    const std::size_t blocks[] = {5, 2, 4, 8};
    for (std::size_t i = 0; i < 4; ++i) {
        CHECK_EQ(example.gpus[0].getBlocksForMemory(example.pool.eligible[i]->getMaxNeededMemory()), blocks[i]);
    }
    const std::size_t prefix[] = {0, 0, 2, 3};
    for (std::size_t i = 0; i < 4; ++i) {
        std::size_t h = example.gpus[0].findLongestCachedPrefix(example.pool.eligible[i]->getModel().getId(), 4,
                                                                example.pool.eligible[i]->getCacheableTokens()).matchedTokens;
        CHECK_EQ(h, prefix[i]);
    }
}

TEST(every_policy_returns_a_permutation_of_the_indices) {
    PdfExample example;
    ArrivalOrderPolicy arrival;
    ShortestJobPolicy shortest;
    LongestPrefixPolicy longest;
    const SchedulingPolicy* policies[] = {&arrival, &shortest, &longest};
    for (int i = 0; i < 3; ++i) {
        Order order = policies[i]->choose(example.pool.eligible, example.gpus);
        CHECK(isPermutation(order, 4));
    }
}

TEST(every_policy_handles_no_requests_and_one_request) {
    Model model("gpt", 2);
    std::vector<GPU> gpus = oneGpu();
    ArrivalOrderPolicy arrival;
    ShortestJobPolicy shortest;
    LongestPrefixPolicy longest;
    const SchedulingPolicy* policies[] = {&arrival, &shortest, &longest};
    Pool none, single;
    single.add(new GenerativeRequest(1, model, 0, "a b", "c", 1));
    for (int i = 0; i < 3; ++i) {
        CHECK(policies[i]->choose(none.eligible, gpus).empty());
        Order order = policies[i]->choose(single.eligible, gpus);
        CHECK_EQ(show(order), "[0]");
    }
}

TEST(a_policy_does_not_change_the_requests_or_the_gpus) {
    PdfExample example;
    ArrivalOrderPolicy arrival;
    ShortestJobPolicy shortest;
    LongestPrefixPolicy longest;
    const SchedulingPolicy* policies[] = {&arrival, &shortest, &longest};
    std::vector<const Request*> before = example.pool.eligible;
    std::size_t availableBefore = example.gpus[0].availableSlots();
    std::string outputBefore = example.pool.eligible[3]->getOutput();
    for (int i = 0; i < 3; ++i) {
        policies[i]->choose(example.pool.eligible, example.gpus);
        policies[i]->choose(example.pool.eligible, example.gpus);
    }
    CHECK(example.pool.eligible == before);   // the same pointers in the same order
    CHECK_EQ(example.gpus[0].availableSlots(), availableBefore);
    CHECK_EQ(example.pool.eligible[3]->getOutput(), outputBefore);
    CHECK(!example.pool.eligible[3]->finished());
    CHECK_EQ(example.pool.eligible[3]->getNeedToUnreserve(), 0u);
    // the cache is the same: the policy only looked at it
    CHECK_EQ(example.gpus[0].findLongestCachedPrefix("llama", 4, toks("the cat sat down")).matchedTokens, 3u);
}

TEST(the_same_input_always_gives_the_same_order) {
    PdfExample example;
    LongestPrefixPolicy longest;
    Order first = longest.choose(example.pool.eligible, example.gpus);
    for (int i = 0; i < 5; ++i) {
        CHECK_EQ(show(longest.choose(example.pool.eligible, example.gpus)), show(first));
    }
}

TEST(a_policy_can_be_used_through_a_base_pointer_and_deleted) {
    PdfExample example;
    std::vector<std::unique_ptr<SchedulingPolicy> > policies;
    policies.push_back(std::unique_ptr<SchedulingPolicy>(new ArrivalOrderPolicy()));
    policies.push_back(std::unique_ptr<SchedulingPolicy>(new ShortestJobPolicy()));
    policies.push_back(std::unique_ptr<SchedulingPolicy>(new LongestPrefixPolicy()));
    for (std::size_t i = 0; i < policies.size(); ++i) {
        CHECK(isPermutation(policies[i]->choose(example.pool.eligible, example.gpus), 4));
    }
}   // valgrind: the virtual destructor deletes each policy correctly

// ========================================================================================== arrival order

TEST(arrival_order_puts_the_lower_admission_cycle_first) {
    Model model("gpt", 2);
    Pool pool;
    pool.add(new GenerativeRequest(1, model, 5, "a", "b", 1));
    pool.add(new GenerativeRequest(2, model, 2, "a", "b", 1));
    pool.add(new GenerativeRequest(3, model, 9, "a", "b", 1));
    pool.add(new GenerativeRequest(4, model, 0, "a", "b", 1));
    ArrivalOrderPolicy policy;
    Order order = policy.choose(pool.eligible, oneGpu());
    CHECK_EQ(ids(order, pool.eligible), "[4 2 1 3]");
    CHECK_EQ(show(order), "[3 1 0 2]");   // indices into eligible, not ids
}

TEST(arrival_order_breaks_ties_by_the_lower_id) {
    Model model("gpt", 2);
    Pool pool;
    pool.add(new GenerativeRequest(9, model, 0, "a", "b", 1));
    pool.add(new GenerativeRequest(3, model, 0, "a", "b", 1));
    pool.add(new GenerativeRequest(7, model, 0, "a", "b", 1));
    ArrivalOrderPolicy policy;
    CHECK_EQ(ids(policy.choose(pool.eligible, oneGpu()), pool.eligible), "[3 7 9]");
}

TEST(arrival_order_uses_the_cycle_first_and_the_id_second) {
    Model model("gpt", 2);
    Pool pool;
    pool.add(new GenerativeRequest(1, model, 4, "a", "b", 1));
    pool.add(new GenerativeRequest(8, model, 2, "a", "b", 1));
    pool.add(new GenerativeRequest(5, model, 4, "a", "b", 1));
    pool.add(new GenerativeRequest(2, model, 2, "a", "b", 1));
    ArrivalOrderPolicy policy;
    CHECK_EQ(ids(policy.choose(pool.eligible, oneGpu()), pool.eligible), "[2 8 1 5]");
}

TEST(arrival_order_ignores_the_size_and_the_cache_and_the_kind_of_request) {
    Model gen("gpt", 2), emb("e5", 2);
    Pool pool;
    pool.add(new GenerativeRequest(1, gen, 3, "a b c d e f g h", "i j k l", 20));   // big, but it arrived first
    pool.add(new EmbeddingRequest(2, emb, 1, "x"));
    pool.add(new GenerativeRequest(3, gen, 2, "a", "b", 1));
    std::vector<GPU> gpus = oneGpu();
    cache(gpus[0], *pool.owned[0], "a b", "gpt");
    ArrivalOrderPolicy policy;
    CHECK_EQ(ids(policy.choose(pool.eligible, gpus), pool.eligible), "[2 3 1]");
}

// =========================================================================================== shortest job

TEST(shortest_job_puts_the_request_with_fewer_blocks_first) {
    Model model("gpt", 2);   // 2 tokens per block with blockSize 4
    Pool pool;
    pool.add(new GenerativeRequest(1, model, 0, "a b c d", "e f", 2));   // 6 tokens: 3 blocks
    pool.add(new GenerativeRequest(2, model, 0, "a", "b", 1));           // 2 tokens: 1 block
    pool.add(new GenerativeRequest(3, model, 0, "a b", "c d", 2));       // 4 tokens: 2 blocks
    ShortestJobPolicy policy;
    CHECK_EQ(ids(policy.choose(pool.eligible, oneGpu()), pool.eligible), "[2 3 1]");
}

TEST(shortest_job_counts_blocks_and_not_tokens_or_integers) {
    Model model("gpt", 2);
    Pool pool;
    pool.add(new GenerativeRequest(1, model, 0, "a b c", "d", 1));   // 4 tokens: 2 blocks
    pool.add(new GenerativeRequest(2, model, 0, "a", "b c", 2));     // 3 tokens: 2 blocks (rounded up)
    pool.add(new GenerativeRequest(3, model, 0, "a b", "c", 1));     // 3 tokens: 2 blocks
    ShortestJobPolicy policy;
    // all need 2 blocks, although they have 4, 3 and 3 tokens: the order is by id
    CHECK_EQ(ids(policy.choose(pool.eligible, oneGpu()), pool.eligible), "[1 2 3]");
}

TEST(shortest_job_uses_the_cap_and_not_the_real_output) {
    Model model("gpt", 2);
    Pool pool;
    pool.add(new GenerativeRequest(1, model, 0, "a b", "x", 6));   // the output is 1 token, the cap is 6: 4 blocks
    pool.add(new GenerativeRequest(2, model, 0, "a b", "x y z w", 2));   // the cap is 2: 2 blocks
    ShortestJobPolicy policy;
    CHECK_EQ(ids(policy.choose(pool.eligible, oneGpu()), pool.eligible), "[2 1]");
}

TEST(shortest_job_breaks_ties_by_the_lower_id) {
    Model model("gpt", 2);
    Pool pool;
    pool.add(new GenerativeRequest(6, model, 0, "a", "b", 1));
    pool.add(new GenerativeRequest(2, model, 0, "c", "d", 1));
    pool.add(new GenerativeRequest(4, model, 0, "e", "f", 1));
    ShortestJobPolicy policy;
    CHECK_EQ(ids(policy.choose(pool.eligible, oneGpu()), pool.eligible), "[2 4 6]");
}

TEST(shortest_job_counts_the_workspace_of_an_embedding_request) {
    Model model("gpt", 2);   // the workspace is 2 * 2 = 4 integers: 1 block of 4
    Pool pool;
    pool.add(new GenerativeRequest(1, model, 0, "a b", "c d", 2));   // 2 blocks
    pool.add(new EmbeddingRequest(2, model, 0, "a b c d e f g h"));  // 1 block, however long the prompt is
    pool.add(new GenerativeRequest(3, model, 0, "a", "b", 1));       // 1 block
    ShortestJobPolicy policy;
    CHECK_EQ(ids(policy.choose(pool.eligible, oneGpu()), pool.eligible), "[2 3 1]");   // 2 and 3 tie: id
}

TEST(shortest_job_does_not_depend_on_the_cache) {
    Model model("gpt", 2);
    Pool pool;
    pool.add(new GenerativeRequest(1, model, 0, "a b c d", "e f", 2));   // 3 blocks, but its prompt is cached
    pool.add(new GenerativeRequest(2, model, 0, "x", "y", 1));           // 1 block
    std::vector<GPU> gpus = oneGpu();
    cache(gpus[0], *pool.owned[0], "a b", "gpt");
    cache(gpus[0], *pool.owned[0], "a b c d", "gpt");
    ShortestJobPolicy policy;
    CHECK_EQ(ids(policy.choose(pool.eligible, gpus), pool.eligible), "[2 1]");
}

// ========================================================================================= longest prefix

TEST(longest_prefix_puts_the_longer_cached_prefix_first) {
    Model model("gpt", 2);
    Pool pool;
    pool.add(new GenerativeRequest(1, model, 0, "x y z w", "o", 1));   // h = 0
    pool.add(new GenerativeRequest(2, model, 0, "a b c d e", "o", 1)); // h = 4
    pool.add(new GenerativeRequest(3, model, 0, "a b q r", "o", 1));   // h = 2
    std::vector<GPU> gpus = oneGpu();
    cache(gpus[0], *pool.owned[0], "a b", "gpt");
    cache(gpus[0], *pool.owned[0], "a b c d", "gpt");
    LongestPrefixPolicy policy;
    CHECK_EQ(ids(policy.choose(pool.eligible, gpus), pool.eligible), "[2 3 1]");
}

TEST(longest_prefix_breaks_ties_by_the_lower_id_also_for_equal_nonzero_prefixes) {
    Model model("gpt", 2);
    Pool pool;
    pool.add(new GenerativeRequest(8, model, 0, "a b x y", "o", 1));
    pool.add(new GenerativeRequest(3, model, 0, "a b z w", "o", 1));
    pool.add(new GenerativeRequest(5, model, 0, "p q r s", "o", 1));
    pool.add(new GenerativeRequest(1, model, 0, "p q t u", "o", 1));
    std::vector<GPU> gpus = oneGpu();
    cache(gpus[0], *pool.owned[0], "a b", "gpt");
    LongestPrefixPolicy policy;
    CHECK_EQ(ids(policy.choose(pool.eligible, gpus), pool.eligible), "[3 8 1 5]");
}

TEST(longest_prefix_looks_at_every_gpu_and_takes_the_best) {
    Model model("gpt", 2);
    Pool pool;
    pool.add(new GenerativeRequest(1, model, 0, "a b c d", "o", 1));   // 4 on GPU 1
    pool.add(new GenerativeRequest(2, model, 0, "m n o p", "o", 1));   // 2 on GPU 0
    pool.add(new GenerativeRequest(3, model, 0, "x y x y", "o", 1));   // none
    std::vector<GPU> gpus;
    gpus.push_back(GPU(10, 4));
    gpus.push_back(GPU(10, 4));
    cache(gpus[0], *pool.owned[0], "m n", "gpt");
    cache(gpus[0], *pool.owned[0], "a b", "gpt");                       // GPU 0 knows only 2 tokens of request 1
    cache(gpus[1], *pool.owned[0], "a b", "gpt");
    cache(gpus[1], *pool.owned[0], "a b c d", "gpt");
    LongestPrefixPolicy policy;
    CHECK_EQ(ids(policy.choose(pool.eligible, gpus), pool.eligible), "[1 2 3]");
}

TEST(longest_prefix_ignores_the_cache_of_another_model) {
    Model gpt("gpt", 2), llama("llama", 2);
    Pool pool;
    pool.add(new GenerativeRequest(1, gpt, 0, "a b c d", "o", 1));     // the cache holds llama blocks
    pool.add(new GenerativeRequest(2, llama, 0, "a b c d", "o", 1));   // h = 4
    std::vector<GPU> gpus = oneGpu();
    cache(gpus[0], *pool.owned[1], "a b", "llama");
    cache(gpus[0], *pool.owned[1], "a b c d", "llama");
    LongestPrefixPolicy policy;
    CHECK_EQ(ids(policy.choose(pool.eligible, gpus), pool.eligible), "[2 1]");
}

TEST(longest_prefix_gives_an_embedding_request_a_prefix_of_zero) {
    Model gen("gpt", 2), emb("gpt", 2);   // even the same model id
    Pool pool;
    pool.add(new EmbeddingRequest(1, emb, 0, "a b c d"));
    pool.add(new GenerativeRequest(2, gen, 0, "x y x y", "o", 1));   // h = 0 too
    pool.add(new GenerativeRequest(3, gen, 0, "a b c d", "o", 1));   // h = 4
    std::vector<GPU> gpus = oneGpu();
    cache(gpus[0], *pool.owned[2], "a b", "gpt");
    cache(gpus[0], *pool.owned[2], "a b c d", "gpt");
    LongestPrefixPolicy policy;
    CHECK_EQ(ids(policy.choose(pool.eligible, gpus), pool.eligible), "[3 1 2]");   // 1 and 2 tie: id
}

TEST(longest_prefix_follows_the_content_of_the_gpu_right_now) {
    Model model("gpt", 2);
    Pool pool;
    pool.add(new GenerativeRequest(1, model, 0, "x y", "o", 1));
    pool.add(new GenerativeRequest(2, model, 0, "a b", "o", 1));
    std::vector<GPU> gpus = oneGpu(2, 4);
    LongestPrefixPolicy policy;
    CHECK_EQ(ids(policy.choose(pool.eligible, gpus), pool.eligible), "[1 2]");   // nothing cached: by id
    cache(gpus[0], *pool.owned[0], "a b", "gpt");
    CHECK_EQ(ids(policy.choose(pool.eligible, gpus), pool.eligible), "[2 1]");   // request 2 has a prefix now
    cache(gpus[0], *pool.owned[0], "x y", "gpt");                                 // the GPU has 2 slots: "a b" is evicted
    CHECK_EQ(ids(policy.choose(pool.eligible, gpus), pool.eligible), "[1 2]");   // now request 1 has the prefix
}

// ============================================================================ the example of the PDF

TEST(the_pdf_example_in_arrival_order) {
    PdfExample example;
    ArrivalOrderPolicy policy;
    Order order = policy.choose(example.pool.eligible, example.gpus);
    CHECK_EQ(ids(order, example.pool.eligible), "[3 4 5 6]");
}

TEST(the_pdf_example_in_shortest_job_order) {
    PdfExample example;
    ShortestJobPolicy policy;
    Order order = policy.choose(example.pool.eligible, example.gpus);
    CHECK_EQ(ids(order, example.pool.eligible), "[4 5 3 6]");
}

TEST(the_pdf_example_in_longest_prefix_order) {
    PdfExample example;
    LongestPrefixPolicy policy;
    Order order = policy.choose(example.pool.eligible, example.gpus);
    CHECK_EQ(ids(order, example.pool.eligible), "[6 5 3 4]");   // 3 and 4 tie with h = 0: 3 has the lower id
}

TEST(the_pdf_example_gives_indices_for_any_order_of_the_eligible_list) {
    PdfExample example;
    // the same requests, listed in another order: the policies return indices into THIS list
    std::vector<const Request*> shuffled;
    const int positions[] = {3, 0, 2, 1};   // ids 6, 3, 5, 4
    for (int i = 0; i < 4; ++i) {
        shuffled.push_back(example.pool.eligible[positions[i]]);
    }
    ArrivalOrderPolicy arrival;
    ShortestJobPolicy shortest;
    LongestPrefixPolicy longest;
    CHECK_EQ(ids(arrival.choose(shuffled, example.gpus), shuffled), "[3 4 5 6]");
    CHECK_EQ(show(arrival.choose(shuffled, example.gpus)), "[1 3 2 0]");
    CHECK_EQ(ids(shortest.choose(shuffled, example.gpus), shuffled), "[4 5 3 6]");
    CHECK_EQ(show(shortest.choose(shuffled, example.gpus)), "[3 2 1 0]");
    CHECK_EQ(ids(longest.choose(shuffled, example.gpus), shuffled), "[6 5 3 4]");
    CHECK_EQ(show(longest.choose(shuffled, example.gpus)), "[0 2 1 3]");
}

// =================================================================================================== clone

TEST(clone_returns_a_new_policy_of_the_same_kind) {
    ArrivalOrderPolicy arrival;
    ShortestJobPolicy shortest;
    LongestPrefixPolicy longest;
    std::unique_ptr<SchedulingPolicy> a(arrival.clone()), s(shortest.clone()), l(longest.clone());
    CHECK(a.get() != nullptr && s.get() != nullptr && l.get() != nullptr);
    CHECK(a.get() != &arrival && s.get() != &shortest && l.get() != &longest);
    CHECK(dynamic_cast<ArrivalOrderPolicy*>(a.get()) != nullptr);
    CHECK(dynamic_cast<ShortestJobPolicy*>(s.get()) != nullptr);
    CHECK(dynamic_cast<LongestPrefixPolicy*>(l.get()) != nullptr);
    CHECK(dynamic_cast<ShortestJobPolicy*>(a.get()) == nullptr);
}

TEST(a_cloned_policy_chooses_like_the_original) {
    PdfExample example;
    ArrivalOrderPolicy arrival;
    ShortestJobPolicy shortest;
    LongestPrefixPolicy longest;
    const SchedulingPolicy* originals[] = {&arrival, &shortest, &longest};
    for (int i = 0; i < 3; ++i) {
        std::unique_ptr<SchedulingPolicy> clone(originals[i]->clone());
        CHECK_EQ(show(clone->choose(example.pool.eligible, example.gpus)),
                 show(originals[i]->choose(example.pool.eligible, example.gpus)));
    }
}

TEST(a_clone_survives_its_original) {
    PdfExample example;
    std::unique_ptr<SchedulingPolicy> clone;
    {
        LongestPrefixPolicy original;
        clone.reset(original.clone());
    }
    CHECK_EQ(ids(clone->choose(example.pool.eligible, example.gpus), example.pool.eligible), "[6 5 3 4]");
}

TEST(a_clone_of_a_clone_works) {
    PdfExample example;
    ShortestJobPolicy original;
    std::unique_ptr<SchedulingPolicy> first(original.clone());
    std::unique_ptr<SchedulingPolicy> second(first->clone());
    CHECK(dynamic_cast<ShortestJobPolicy*>(second.get()) != nullptr);
    CHECK_EQ(ids(second->choose(example.pool.eligible, example.gpus), example.pool.eligible), "[4 5 3 6]");
}

// ====================================================================== a simple oracle on random requests

namespace {

struct Random {
    unsigned state;
    explicit Random(unsigned seed) : state(seed) {}
    unsigned next(unsigned bound) {
        state = state * 1103515245u + 12345u;
        return (state >> 16) % bound;
    }
};

struct Row {
    int index, id, cycle;
    std::size_t blocks, prefix;
};

bool byCycle(const Row& a, const Row& b) { return a.cycle != b.cycle ? a.cycle < b.cycle : a.id < b.id; }
bool byBlocks(const Row& a, const Row& b) { return a.blocks != b.blocks ? a.blocks < b.blocks : a.id < b.id; }
bool byPrefix(const Row& a, const Row& b) { return a.prefix != b.prefix ? a.prefix > b.prefix : a.id < b.id; }

Order oracle(const std::vector<Row>& rows, bool (*before)(const Row&, const Row&)) {
    std::vector<Row> sorted = rows;
    std::sort(sorted.begin(), sorted.end(), before);
    Order order;
    for (std::size_t i = 0; i < sorted.size(); ++i) {
        order.push_back(sorted[i].index);
    }
    return order;
}

}  // namespace

TEST(the_three_policies_agree_with_a_simple_sort_on_many_random_sets_of_requests) {
    Model small("m1", 2), big("m2", 4);
    const char* words[] = {"a", "b", "c", "d", "e", "f"};
    Random random(12345);
    for (int round = 0; round < 150; ++round) {
        std::vector<GPU> gpus;
        gpus.push_back(GPU(30, 8));
        gpus.push_back(GPU(30, 8));
        Pool pool;
        std::size_t count = 1 + random.next(12);
        std::vector<int> usedIds;
        for (std::size_t i = 0; i < count; ++i) {
            int id = 1 + random.next(40);
            while (std::find(usedIds.begin(), usedIds.end(), id) != usedIds.end()) {
                id = 1 + random.next(40);   // ids are unique in a simulation
            }
            usedIds.push_back(id);
            const Model& model = random.next(2) ? small : big;
            std::string prompt, output;
            for (unsigned w = 0, n = random.next(7); w < n; ++w) {
                prompt += std::string(w ? " " : "") + words[random.next(6)];
            }
            for (unsigned w = 0, n = random.next(4); w < n; ++w) {
                output += std::string(w ? " " : "") + words[random.next(6)];
            }
            int cycle = random.next(5);
            if (random.next(5) == 0) {
                pool.add(new EmbeddingRequest(id, model, cycle, prompt));
            } else {
                pool.add(new GenerativeRequest(id, model, cycle, prompt, output, random.next(6)));
            }
        }
        // some cached prefixes on random GPUs
        for (int blocksToCache = random.next(5); blocksToCache > 0; --blocksToCache) {
            std::size_t g = random.next(2);
            std::string prefix = std::string(words[random.next(6)]) + " " + words[random.next(6)];
            const char* modelId = random.next(2) ? "m1" : "m2";
            cache(gpus[g], *pool.owned[0], prefix, modelId);
        }

        std::vector<Row> rows;
        for (std::size_t i = 0; i < pool.eligible.size(); ++i) {
            const Request* r = pool.eligible[i];
            Row row;
            row.index = static_cast<int>(i);
            row.id = r->getId();
            row.cycle = r->getAdmissionCycle();
            row.blocks = gpus[0].getBlocksForMemory(r->getMaxNeededMemory());
            row.prefix = 0;
            if (!r->getCacheableTokens().empty()) {
                for (std::size_t g = 0; g < gpus.size(); ++g) {
                    std::size_t h = gpus[g].findLongestCachedPrefix(r->getModel().getId(), r->getModel().getEmbeddingSize(),
                                                                     r->getCacheableTokens()).matchedTokens;
                    row.prefix = std::max(row.prefix, h);
                }
            }
            rows.push_back(row);
        }

        ArrivalOrderPolicy arrival;
        ShortestJobPolicy shortest;
        LongestPrefixPolicy longest;
        std::string context = "round " + std::to_string(round);
        CASE_CHECK(arrival.choose(pool.eligible, gpus) == oracle(rows, byCycle), context);
        CASE_CHECK(shortest.choose(pool.eligible, gpus) == oracle(rows, byBlocks), context);
        CASE_CHECK(longest.choose(pool.eligible, gpus) == oracle(rows, byPrefix), context);
    }
}

int main() {
    return mini::runAll();
}
