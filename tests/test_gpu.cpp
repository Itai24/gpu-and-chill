// Tests for GPU (PDF section 4.4.3 and 4.2). Written before the implementation (TDD): they fail until
// src/GPU.cpp exists. They use only the public functions that are declared in include/GPU.h, so they do not
// force any private design on you: what is "inside" the GPU is observed through availableSlots(),
// findLongestCachedPrefix(), readFromBlock() and the behavior of allocateBlock().
//
// How the tests create blocks: a real request owns them. take() reserves one block for a request and allocates it
// (the request then holds it). cache() does that, gives the block its prefix key and releases it, which leaves an
// idle cached block, like a finished request does.
//
// Reading guide (t = tokens per block = blockSize / embeddingSize; most tests use blockSize 4 and embeddingSize 2,
// so t = 2):
//   - a slot is empty, active (reference count above 0) or idle (reference count 0, it has a key);
//   - availableSlots() = blocksNum - active blocks - reserved blocks, so an idle block counts as available;
//   - allocateBlock uses the lowest empty slot and, only if there is none, evicts the idle block with the lowest slot.
#include <cstddef>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "GPU.h"
#include "Model.h"
#include "Request.h"
#include "mini_test.h"

namespace {

typedef std::vector<std::string> Tokens;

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

// Reserve one block for the request and allocate it: the request now holds a new, empty KV block.
std::size_t take(GPU& gpu, const Request& owner) {
    gpu.reserve(1, owner);
    return gpu.allocateBlock(owner);
}

// A cached idle block: allocated, given its key, released (as when a request finished it).
std::size_t cache(GPU& gpu, const Request& owner, const std::string& prefix, const std::string& modelId = "gpt") {
    std::size_t slot = take(gpu, owner);
    gpu.assignPrefixToBlock(slot, toks(prefix), modelId);
    gpu.release(slot);
    return slot;
}

PrefixMatch match(const GPU& gpu, const std::string& prompt, const std::string& modelId = "gpt",
                  std::size_t embeddingSize = 2) {
    return gpu.findLongestCachedPrefix(modelId, embeddingSize, toks(prompt));
}

// The slots of the cached blocks for a prompt, as text, for readable failures: "2 tokens in 0 1"
std::string describe(const PrefixMatch& m) {
    std::string text = std::to_string(m.matchedTokens) + " tokens in";
    for (std::size_t i = 0; i < m.blockIds.size(); ++i) {
        text += " " + std::to_string(m.blockIds[i]);
    }
    return text;
}

#define CHECK_MATCH(gpu, prompt, expected) CHECK_EQ(describe(match((gpu), (prompt))), std::string(expected))

}  // namespace

// ============================================================================================ construction

TEST(a_new_gpu_has_all_its_slots_available) {
    CHECK_EQ(GPU(10, 4).availableSlots(), 10u);
    CHECK_EQ(GPU(1, 4).availableSlots(), 1u);
    CHECK_EQ(GPU(0, 4).availableSlots(), 0u);
}

TEST(a_gpu_knows_its_block_size) {
    CHECK_EQ(GPU(10, 4).getBlockSize(), 4u);
    CHECK_EQ(GPU(3, 16).getBlockSize(), 16u);
}

TEST(blocks_for_memory_rounds_up) {
    GPU gpu(10, 4);
    CHECK_EQ(gpu.getBlocksForMemory(0), 0u);
    CHECK_EQ(gpu.getBlocksForMemory(1), 1u);
    CHECK_EQ(gpu.getBlocksForMemory(4), 1u);
    CHECK_EQ(gpu.getBlocksForMemory(5), 2u);
    CHECK_EQ(gpu.getBlocksForMemory(8), 2u);
    CHECK_EQ(gpu.getBlocksForMemory(9), 3u);
    CHECK_EQ(GPU(10, 10).getBlocksForMemory(25), 3u);
}

TEST(a_new_gpu_finds_nothing_in_its_cache) {
    GPU gpu(10, 4);
    CHECK_MATCH(gpu, "a b c d", "0 tokens in");
}

// ============================================================================================ reservations

TEST(reserving_takes_slots_and_unreserving_gives_them_back) {
    Model model("gpt", 2);
    GenerativeRequest request(1, model, 0, "a", "b", 1);
    GPU gpu(10, 4);
    gpu.reserve(3, request);
    CHECK_EQ(gpu.availableSlots(), 7u);
    gpu.unreserve(2, request);
    CHECK_EQ(gpu.availableSlots(), 9u);
    gpu.unreserve(1, request);
    CHECK_EQ(gpu.availableSlots(), 10u);
}

TEST(a_request_can_reserve_in_several_steps) {
    Model model("gpt", 2);
    GenerativeRequest request(1, model, 0, "a", "b", 1);
    GPU gpu(10, 4);
    gpu.reserve(2, request);
    gpu.reserve(3, request);
    CHECK_EQ(gpu.availableSlots(), 5u);
    gpu.unreserve(5, request);
    CHECK_EQ(gpu.availableSlots(), 10u);
}

TEST(reservations_of_different_requests_add_up) {
    Model model("gpt", 2);
    GenerativeRequest a(1, model, 0, "a", "b", 1), b(2, model, 0, "a", "b", 1);
    GPU gpu(10, 4);
    gpu.reserve(2, a);
    gpu.reserve(3, b);
    CHECK_EQ(gpu.availableSlots(), 5u);
    gpu.unreserve(2, a);
    CHECK_EQ(gpu.availableSlots(), 7u);
    gpu.unreserve(3, b);
    CHECK_EQ(gpu.availableSlots(), 10u);
}

// ===================================================================================== allocating blocks

TEST(allocating_uses_the_lowest_empty_slot) {
    Model model("gpt", 2);
    GenerativeRequest owner(1, model, 0, "a", "b", 1);
    GPU gpu(5, 4);
    CHECK_EQ(take(gpu, owner), 0u);
    CHECK_EQ(take(gpu, owner), 1u);
    CHECK_EQ(take(gpu, owner), 2u);
}

TEST(allocating_consumes_the_reservation_so_the_available_slots_do_not_change) {
    Model model("gpt", 2);
    GenerativeRequest owner(1, model, 0, "a", "b", 1);
    GPU gpu(10, 4);
    gpu.reserve(3, owner);
    CHECK_EQ(gpu.availableSlots(), 7u);
    gpu.allocateBlock(owner);   // one reserved block becomes one active block
    CHECK_EQ(gpu.availableSlots(), 7u);
    gpu.allocateBlock(owner);
    gpu.allocateBlock(owner);
    CHECK_EQ(gpu.availableSlots(), 7u);   // 3 active, none reserved any more
}

TEST(a_new_block_is_all_zeros) {
    Model model("gpt", 2);
    GenerativeRequest owner(1, model, 0, "a", "b", 1);
    GPU gpu(3, 8);
    std::size_t slot = take(gpu, owner);
    for (std::size_t offset = 0; offset < 8; ++offset) {
        CHECK_EQ(gpu.readFromBlock(slot, offset), 0);
    }
}

TEST(writing_and_reading_a_block) {
    Model model("gpt", 2);
    GenerativeRequest owner(1, model, 0, "a", "b", 1);
    GPU gpu(3, 4);
    std::size_t a = take(gpu, owner), b = take(gpu, owner);
    gpu.writeToBlock(a, 0, 11);
    gpu.writeToBlock(a, 3, -7);
    gpu.writeToBlock(b, 0, 99);
    CHECK_EQ(gpu.readFromBlock(a, 0), 11);
    CHECK_EQ(gpu.readFromBlock(a, 3), -7);
    CHECK_EQ(gpu.readFromBlock(a, 1), 0);
    CHECK_EQ(gpu.readFromBlock(b, 0), 99);   // another block is not affected
    gpu.writeToBlock(a, 0, 12);
    CHECK_EQ(gpu.readFromBlock(a, 0), 12);
}

TEST(allocating_for_an_embedding_request_creates_a_block_too) {
    Model model("e5", 2);
    EmbeddingRequest owner(1, model, 0, "a b");
    GPU gpu(3, 4);
    std::size_t slot = take(gpu, owner);
    gpu.writeToBlock(slot, 2, 5);
    CHECK_EQ(gpu.readFromBlock(slot, 2), 5);
}

// ================================================================================ releasing and idle blocks

TEST(releasing_a_block_without_a_key_empties_its_slot) {
    Model model("gpt", 2);
    GenerativeRequest owner(1, model, 0, "a", "b", 1);
    GPU gpu(3, 4);
    std::size_t slot = take(gpu, owner);   // a partly filled block never gets a key
    CHECK_EQ(gpu.availableSlots(), 2u);
    gpu.release(slot);
    CHECK_EQ(gpu.availableSlots(), 3u);
    CHECK_EQ(take(gpu, owner), slot);      // the slot is empty again: it is the lowest empty one
}

TEST(releasing_a_block_with_a_key_keeps_it_idle_and_cached) {
    Model model("gpt", 2);
    GenerativeRequest owner(1, model, 0, "a", "b", 1);
    GPU gpu(3, 4);
    std::size_t slot = take(gpu, owner);
    gpu.assignPrefixToBlock(slot, toks("a b"), "gpt");
    gpu.release(slot);
    CHECK_EQ(gpu.availableSlots(), 3u);       // an idle block counts as available
    CHECK_MATCH(gpu, "a b", "2 tokens in 0");
    CHECK_EQ(take(gpu, owner), 1u);           // the idle block is not an empty slot: it is not reused yet
}

TEST(releasing_an_embedding_workspace_deletes_it) {
    Model model("e5", 2);
    EmbeddingRequest owner(1, model, 0, "a b");
    GPU gpu(3, 4);
    std::size_t slot = take(gpu, owner);
    gpu.release(slot);
    CHECK_EQ(gpu.availableSlots(), 3u);
    CHECK_EQ(take(gpu, owner), slot);   // the slot is empty again
    CHECK_MATCH(gpu, "a b", "0 tokens in");
}

TEST(a_block_stays_active_until_every_holder_released_it) {
    Model model("gpt", 2);
    GenerativeRequest owner(1, model, 0, "a", "b", 1);
    GPU gpu(3, 4);
    std::size_t slot = take(gpu, owner);
    gpu.assignPrefixToBlock(slot, toks("a b"), "gpt");
    gpu.acquire(slot);   // a second request shares the block
    gpu.release(slot);
    CHECK_EQ(gpu.availableSlots(), 2u);   // still held by one: active
    gpu.release(slot);
    CHECK_EQ(gpu.availableSlots(), 3u);   // now idle
    CHECK_MATCH(gpu, "a b", "2 tokens in 0");
}

TEST(acquiring_an_idle_block_makes_it_active_again) {
    Model model("gpt", 2);
    GenerativeRequest owner(1, model, 0, "a", "b", 1);
    GPU gpu(3, 4);
    std::size_t slot = cache(gpu, owner, "a b");
    CHECK_EQ(gpu.availableSlots(), 3u);
    gpu.acquire(slot);
    CHECK_EQ(gpu.availableSlots(), 2u);
    gpu.release(slot);
    CHECK_EQ(gpu.availableSlots(), 3u);
    CHECK_MATCH(gpu, "a b", "2 tokens in 0");   // and it is still cached
}

// ==================================================================================================== eviction

TEST(with_no_empty_slot_the_idle_block_with_the_lowest_slot_is_evicted) {
    Model model("gpt", 2);
    GenerativeRequest owner(1, model, 0, "a", "b", 1);
    GPU gpu(3, 4);
    cache(gpu, owner, "a b");
    cache(gpu, owner, "c d");
    cache(gpu, owner, "e f");
    CHECK_EQ(gpu.availableSlots(), 3u);
    std::size_t slot = take(gpu, owner);   // no empty slot: slot 0 is evicted
    CHECK_EQ(slot, 0u);
    CHECK_MATCH(gpu, "a b", "0 tokens in");
    CHECK_MATCH(gpu, "c d", "2 tokens in 1");
    CHECK_MATCH(gpu, "e f", "2 tokens in 2");
    CHECK_EQ(take(gpu, owner), 1u);        // then slot 1 goes
    CHECK_MATCH(gpu, "c d", "0 tokens in");
    CHECK_MATCH(gpu, "e f", "2 tokens in 2");
}

TEST(an_empty_slot_is_used_before_anything_is_evicted) {
    Model model("gpt", 2);
    GenerativeRequest owner(1, model, 0, "a", "b", 1);
    GPU gpu(3, 4);
    cache(gpu, owner, "a b");
    cache(gpu, owner, "c d");   // slot 2 stays empty
    CHECK_EQ(take(gpu, owner), 2u);
    CHECK_MATCH(gpu, "a b", "2 tokens in 0");
    CHECK_MATCH(gpu, "c d", "2 tokens in 1");
}

TEST(only_idle_blocks_are_evicted_never_active_ones) {
    Model model("gpt", 2);
    GenerativeRequest owner(1, model, 0, "a", "b", 1);
    GPU gpu(3, 4);
    std::size_t active = take(gpu, owner);         // slot 0 is active (held)
    gpu.assignPrefixToBlock(active, toks("a b"), "gpt");
    cache(gpu, owner, "c d");                      // slot 1: idle
    cache(gpu, owner, "e f");                      // slot 2: idle
    CHECK_EQ(take(gpu, owner), 1u);                // the lowest IDLE slot, not slot 0
    CHECK_MATCH(gpu, "a b", "2 tokens in 0");      // the active block is still there
    CHECK_MATCH(gpu, "c d", "0 tokens in");
    CHECK_MATCH(gpu, "e f", "2 tokens in 2");
}

TEST(a_block_that_was_acquired_again_is_not_evicted) {
    Model model("gpt", 2);
    GenerativeRequest owner(1, model, 0, "a", "b", 1);
    GPU gpu(2, 4);
    std::size_t first = cache(gpu, owner, "a b");
    cache(gpu, owner, "c d");
    gpu.acquire(first);                // a cache hit: the first block is held again
    CHECK_EQ(take(gpu, owner), 1u);    // so the other idle block is the one that goes
    CHECK_MATCH(gpu, "a b", "2 tokens in 0");
}

// ============================================================================================ prefix cache

TEST(the_cached_prefix_is_a_chain_of_full_blocks) {
    Model model("gpt", 2);
    GenerativeRequest owner(1, model, 0, "a", "b", 1);
    GPU gpu(10, 4);
    cache(gpu, owner, "a b");
    cache(gpu, owner, "a b c d");
    cache(gpu, owner, "a b c d e f");
    CHECK_MATCH(gpu, "a b c d e f g", "6 tokens in 0 1 2");
    CHECK_MATCH(gpu, "a b c d e f", "6 tokens in 0 1 2");     // the whole prompt is cached
    CHECK_MATCH(gpu, "a b c d e", "4 tokens in 0 1");         // a partial block is not part of the prefix
    CHECK_MATCH(gpu, "a b c", "2 tokens in 0");
    CHECK_MATCH(gpu, "a b", "2 tokens in 0");                 // exactly one block
    CHECK_MATCH(gpu, "a", "0 tokens in");                     // less than one block
    CHECK_MATCH(gpu, "", "0 tokens in");
}

TEST(a_different_token_breaks_the_chain) {
    Model model("gpt", 2);
    GenerativeRequest owner(1, model, 0, "a", "b", 1);
    GPU gpu(10, 4);
    cache(gpu, owner, "a b");
    cache(gpu, owner, "a b c d");
    CHECK_MATCH(gpu, "a b c x", "2 tokens in 0");
    CHECK_MATCH(gpu, "a x c d", "0 tokens in");
    CHECK_MATCH(gpu, "x b c d", "0 tokens in");
    CHECK_MATCH(gpu, "b a c d", "0 tokens in");
}

TEST(the_chain_stops_at_the_first_missing_block) {
    Model model("gpt", 2);
    GenerativeRequest owner(1, model, 0, "a", "b", 1);
    GPU gpu(10, 4);
    cache(gpu, owner, "a b");
    cache(gpu, owner, "a b c d e f");   // the block for "a b c d" is missing
    CHECK_MATCH(gpu, "a b c d e f", "2 tokens in 0");   // a later block alone is of no use
    GPU other(10, 4);
    cache(other, owner, "a b c d");      // only the second block of a chain
    CHECK_MATCH(other, "a b c d", "0 tokens in");
}

TEST(the_cache_key_is_the_whole_prefix_and_not_only_the_last_tokens) {
    Model model("gpt", 2);
    GenerativeRequest owner(1, model, 0, "a", "b", 1);
    GPU gpu(10, 4);
    cache(gpu, owner, "a b");
    cache(gpu, owner, "a b c d");
    CHECK_MATCH(gpu, "x y c d", "0 tokens in");        // "c d" is not enough
    CHECK_MATCH(gpu, "a b c d", "4 tokens in 0 1");
}

TEST(the_block_ids_come_in_the_order_of_the_chain_and_not_of_the_slots) {
    Model model("gpt", 2);
    GenerativeRequest owner(1, model, 0, "a", "b", 1);
    GPU gpu(10, 4);
    std::size_t early = take(gpu, owner);   // slot 0 will hold the SECOND block of the chain
    cache(gpu, owner, "a b");               // slot 1: the first block of the chain
    gpu.assignPrefixToBlock(early, toks("a b c d"), "gpt");
    gpu.release(early);
    CHECK_MATCH(gpu, "a b c d", "4 tokens in 1 0");
}

TEST(the_model_is_part_of_the_cache_key) {
    Model model("gpt", 2);
    GenerativeRequest owner(1, model, 0, "a", "b", 1);
    GPU gpu(10, 4);
    cache(gpu, owner, "a b", "gpt");
    cache(gpu, owner, "a b", "llama");
    CHECK_EQ(describe(match(gpu, "a b", "gpt")), "2 tokens in 0");
    CHECK_EQ(describe(match(gpu, "a b", "llama")), "2 tokens in 1");
    CHECK_EQ(describe(match(gpu, "a b", "other")), "0 tokens in");
}

TEST(the_tokens_per_block_come_from_the_embedding_size) {
    Model model("gpt", 2);
    GenerativeRequest owner(1, model, 0, "a", "b", 1);
    GPU gpu(10, 8);                    // blockSize 8
    cache(gpu, owner, "a b");          // a block that holds the first 2 tokens (embedding size 4: t = 2)
    cache(gpu, owner, "a b c d");
    CHECK_EQ(describe(match(gpu, "a b c d", "gpt", 4)), "4 tokens in 0 1");   // t = 2: a block of 2 tokens, then 4
    CHECK_EQ(describe(match(gpu, "a b c d", "gpt", 2)), "4 tokens in 1");     // t = 4: the first block is 4 tokens
}

TEST(a_block_without_a_key_is_not_in_the_cache) {
    Model model("gpt", 2);
    GenerativeRequest owner(1, model, 0, "a", "b", 1);
    GPU gpu(10, 4);
    take(gpu, owner);   // held, but nobody gave it a key
    CHECK_MATCH(gpu, "a b", "0 tokens in");
}

TEST(an_active_block_with_a_key_can_be_found_and_shared) {
    Model model("gpt", 2);
    GenerativeRequest owner(1, model, 0, "a", "b", 1);
    GPU gpu(10, 4);
    std::size_t slot = take(gpu, owner);
    gpu.assignPrefixToBlock(slot, toks("a b"), "gpt");   // the request still holds it
    CHECK_MATCH(gpu, "a b", "2 tokens in 0");
}

TEST(two_blocks_with_the_same_model_and_key_only_the_first_is_cached) {
    Model model("gpt", 2);
    GenerativeRequest a(1, model, 0, "a", "b", 1), b(2, model, 0, "a", "b", 1);
    GPU gpu(4, 4);
    std::size_t first = take(gpu, a);
    std::size_t second = take(gpu, b);
    gpu.assignPrefixToBlock(first, toks("a b"), "gpt");
    gpu.assignPrefixToBlock(second, toks("a b"), "gpt");   // the same prefix computed at the same time
    CHECK_MATCH(gpu, "a b", "2 tokens in 0");
    gpu.release(second);                                   // no key: it is deleted
    CHECK_EQ(gpu.availableSlots(), 3u);
    CHECK_EQ(take(gpu, a), second);                        // its slot is empty again
    gpu.release(first);                                    // the first one stays cached
    CHECK_MATCH(gpu, "a b", "2 tokens in 0");
}

TEST(the_same_key_in_another_model_is_not_a_duplicate) {
    Model model("gpt", 2);
    GenerativeRequest a(1, model, 0, "a", "b", 1), b(2, model, 0, "a", "b", 1);
    GPU gpu(4, 4);
    std::size_t first = take(gpu, a);
    std::size_t second = take(gpu, b);
    gpu.assignPrefixToBlock(first, toks("a b"), "gpt");
    gpu.assignPrefixToBlock(second, toks("a b"), "llama");
    gpu.release(first);
    gpu.release(second);
    CHECK_EQ(describe(match(gpu, "a b", "gpt")), "2 tokens in 0");
    CHECK_EQ(describe(match(gpu, "a b", "llama")), "2 tokens in 1");
}

TEST(a_released_block_with_a_duplicate_key_does_not_hide_the_first_one) {
    Model model("gpt", 2);
    GenerativeRequest a(1, model, 0, "a", "b", 1), b(2, model, 0, "a", "b", 1);
    GPU gpu(4, 4);
    std::size_t first = take(gpu, a);
    gpu.assignPrefixToBlock(first, toks("a b"), "gpt");
    gpu.release(first);                                        // cached and idle
    std::size_t second = take(gpu, b);                         // a new request computes the same prefix again
    gpu.assignPrefixToBlock(second, toks("a b"), "gpt");       // the key exists: this block gets no key
    gpu.release(second);
    CHECK_MATCH(gpu, "a b", "2 tokens in 0");
    CHECK_EQ(gpu.availableSlots(), 4u);
}

// =========================================================================== copying memory between GPUs

TEST(copying_a_chain_copies_the_blocks_their_keys_and_their_data_as_idle_blocks) {
    Model model("gpt", 2);
    GenerativeRequest owner(1, model, 0, "a", "b", 1);
    GPU source(4, 4), target(4, 4);
    std::size_t first = take(source, owner), second = take(source, owner);
    source.writeToBlock(first, 0, 1);
    source.writeToBlock(first, 3, 4);
    source.writeToBlock(second, 2, 77);
    source.assignPrefixToBlock(first, toks("a b"), "gpt");
    source.assignPrefixToBlock(second, toks("a b c d"), "gpt");
    source.release(first);
    source.release(second);

    PrefixMatch chain = match(source, "a b c d");
    target.copyMemoryFromOtherGPU(source, chain.blockIds);

    PrefixMatch copied = match(target, "a b c d");
    CHECK_EQ(copied.matchedTokens, 4u);
    CHECK_EQ(copied.blockIds.size(), 2u);
    CHECK_EQ(target.availableSlots(), 4u);   // the copies are idle: available
    CHECK_EQ(target.readFromBlock(copied.blockIds[0], 0), 1);
    CHECK_EQ(target.readFromBlock(copied.blockIds[0], 3), 4);
    CHECK_EQ(target.readFromBlock(copied.blockIds[1], 2), 77);
    CHECK_EQ(source.availableSlots(), 4u);   // the source did not change
    CHECK_EQ(describe(match(source, "a b c d")), "4 tokens in 0 1");
}

TEST(a_copied_block_is_independent_from_its_source) {
    Model model("gpt", 2);
    GenerativeRequest owner(1, model, 0, "a", "b", 1);
    GPU source(4, 4), target(4, 4);
    std::size_t slot = cache(source, owner, "a b");
    source.acquire(slot);
    source.writeToBlock(slot, 0, 5);
    source.release(slot);
    target.copyMemoryFromOtherGPU(source, match(source, "a b").blockIds);
    std::size_t copy = match(target, "a b").blockIds[0];
    target.acquire(copy);
    target.writeToBlock(copy, 0, 6);
    CHECK_EQ(source.readFromBlock(slot, 0), 5);
    CHECK_EQ(target.readFromBlock(copy, 0), 6);
}

TEST(copying_places_blocks_in_the_lowest_empty_slots) {
    Model model("gpt", 2);
    GenerativeRequest owner(1, model, 0, "a", "b", 1);
    GPU source(4, 4), target(4, 4);
    cache(source, owner, "a b");
    cache(source, owner, "a b c d");
    cache(target, owner, "x y");   // slot 0 is taken
    target.copyMemoryFromOtherGPU(source, match(source, "a b c d").blockIds);
    CHECK_EQ(describe(match(target, "a b c d")), "4 tokens in 1 2");
    CHECK_EQ(describe(match(target, "x y")), "2 tokens in 0");
}

TEST(copying_skips_a_block_whose_key_the_target_already_has) {
    Model model("gpt", 2);
    GenerativeRequest owner(1, model, 0, "a", "b", 1);
    GPU source(2, 4), target(2, 4);
    cache(source, owner, "a b");
    cache(source, owner, "a b c d");
    std::size_t existing = cache(target, owner, "a b");   // the target has the first block already
    target.copyMemoryFromOtherGPU(source, match(source, "a b c d").blockIds);
    // the target has only 2 slots: it fits only because the first block was not copied twice
    CHECK_EQ(describe(match(target, "a b c d")), "4 tokens in " + std::to_string(existing) + " 1");
}

TEST(copying_evicts_the_lowest_idle_block_when_there_is_no_empty_slot) {
    Model model("gpt", 2);
    GenerativeRequest owner(1, model, 0, "a", "b", 1);
    GPU source(4, 4), target(3, 4);
    cache(source, owner, "a b");
    cache(source, owner, "a b c d");
    cache(target, owner, "x y");   // slot 0
    cache(target, owner, "z w");   // slot 1; slot 2 is empty
    target.copyMemoryFromOtherGPU(source, match(source, "a b c d").blockIds);
    // the first copy goes to the empty slot 2, the second evicts the lowest idle block: slot 0
    CHECK_EQ(describe(match(target, "a b c d")), "4 tokens in 2 0");
    CHECK_EQ(describe(match(target, "x y")), "0 tokens in");
    CHECK_EQ(describe(match(target, "z w")), "2 tokens in 1");
}

TEST(copying_never_evicts_a_block_of_the_chain_it_is_copying) {
    Model model("gpt", 2);
    GenerativeRequest owner(1, model, 0, "a", "b", 1);
    GPU source(4, 4), target(2, 4);
    cache(source, owner, "a b");
    cache(source, owner, "a b c d");
    std::size_t chainStart = cache(target, owner, "a b");   // slot 0: already the first block of the chain
    cache(target, owner, "q r");                            // slot 1: unrelated
    target.copyMemoryFromOtherGPU(source, match(source, "a b c d").blockIds);
    // the second block needs a slot: the lowest idle block is slot 0, but it is part of the chain: evict slot 1
    CHECK_EQ(describe(match(target, "a b c d")), "4 tokens in " + std::to_string(chainStart) + " 1");
    CHECK_EQ(describe(match(target, "q r")), "0 tokens in");
}

TEST(copying_an_empty_chain_changes_nothing) {
    Model model("gpt", 2);
    GenerativeRequest owner(1, model, 0, "a", "b", 1);
    GPU source(4, 4), target(4, 4);
    cache(target, owner, "x y");
    target.copyMemoryFromOtherGPU(source, std::vector<std::size_t>());
    CHECK_EQ(target.availableSlots(), 4u);
    CHECK_EQ(describe(match(target, "x y")), "2 tokens in 0");
}

// ====================================================================== copy and move of a GPU (Rule of 5)

TEST(a_copy_of_a_gpu_has_the_same_blocks_keys_and_data) {
    Model model("gpt", 2);
    GenerativeRequest owner(1, model, 0, "a", "b", 1);
    GPU original(5, 4);
    std::size_t idle = cache(original, owner, "a b");
    original.acquire(idle);
    original.writeToBlock(idle, 1, 42);
    original.release(idle);
    std::size_t active = take(original, owner);
    original.writeToBlock(active, 2, -9);

    GPU copy(original);
    CHECK_EQ(copy.availableSlots(), original.availableSlots());
    CHECK_EQ(copy.getBlockSize(), 4u);
    CHECK_EQ(describe(match(copy, "a b")), "2 tokens in " + std::to_string(idle));
    CHECK_EQ(copy.readFromBlock(idle, 1), 42);
    CHECK_EQ(copy.readFromBlock(active, 2), -9);
}

TEST(a_copy_of_a_gpu_is_independent_from_the_original) {
    Model model("gpt", 2);
    GenerativeRequest owner(1, model, 0, "a", "b", 1);
    GPU original(5, 4);
    std::size_t slot = cache(original, owner, "a b");
    original.acquire(slot);
    original.writeToBlock(slot, 0, 1);
    GPU copy(original);
    copy.writeToBlock(slot, 0, 2);
    original.writeToBlock(slot, 1, 3);
    CHECK_EQ(original.readFromBlock(slot, 0), 1);
    CHECK_EQ(copy.readFromBlock(slot, 0), 2);
    CHECK_EQ(copy.readFromBlock(slot, 1), 0);
    take(copy, owner);
    CHECK_EQ(original.availableSlots(), 4u);   // only the copy changed
    CHECK_EQ(copy.availableSlots(), 3u);
}

TEST(the_original_can_be_destroyed_before_its_copy) {
    Model model("gpt", 2);
    GenerativeRequest owner(1, model, 0, "a", "b", 1);
    std::unique_ptr<GPU> original(new GPU(5, 4));
    std::size_t slot = cache(*original, owner, "a b");
    GPU copy(*original);
    original.reset();   // valgrind: no use of freed memory in the copy
    CHECK_EQ(describe(match(copy, "a b")), "2 tokens in " + std::to_string(slot));
    CHECK_EQ(copy.readFromBlock(slot, 0), 0);
}

TEST(a_copy_restores_the_reference_counts_of_the_blocks) {
    Model model("gpt", 2);
    GenerativeRequest owner(1, model, 0, "a", "b", 1);
    GPU original(5, 4);
    std::size_t slot = take(original, owner);
    original.assignPrefixToBlock(slot, toks("a b"), "gpt");
    original.acquire(slot);   // two holders
    GPU copy(original);
    CHECK_EQ(copy.availableSlots(), original.availableSlots());
    copy.release(slot);
    CHECK_EQ(copy.availableSlots(), original.availableSlots());       // one holder is left: still active
    copy.release(slot);
    CHECK_EQ(copy.availableSlots(), original.availableSlots() + 1);   // now idle (and still cached)
    CHECK_EQ(describe(match(copy, "a b")), "2 tokens in " + std::to_string(slot));
    CHECK_EQ(original.availableSlots(), 4u);                          // the original did not move
}

TEST(a_copy_keeps_the_reservations_and_finds_them_for_a_clone_of_the_request) {
    Model model("gpt", 2), copyOfModel("gpt", 2);
    GenerativeRequest request(7, model, 0, "a b c", "x y", 2);
    GPU original(10, 4);
    original.reserve(3, request);
    original.allocateBlock(request);   // one block was created, 2 reservations are left
    GPU copy(original);
    CHECK_EQ(copy.availableSlots(), original.availableSlots());

    // the server copies a GPU and then clones the requests: the copy of the GPU must work with the clone
    std::unique_ptr<Request> clone(request.clone(copyOfModel));
    copy.unreserve(2, *clone);
    CHECK_EQ(copy.availableSlots(), original.availableSlots() + 2);
}

TEST(a_copy_can_keep_allocating_for_a_cloned_request_that_holds_a_reservation) {
    Model model("gpt", 2), copyOfModel("gpt", 2);
    GenerativeRequest request(7, model, 0, "a b c", "x y", 2);
    GPU original(10, 4);
    original.reserve(2, request);
    GPU copy(original);
    std::unique_ptr<Request> clone(request.clone(copyOfModel));
    CHECK_EQ(copy.allocateBlock(*clone), 0u);
    CHECK_EQ(copy.allocateBlock(*clone), 1u);
    CHECK_EQ(copy.availableSlots(), 8u);
}

TEST(copy_assignment_replaces_the_content) {
    Model model("gpt", 2);
    GenerativeRequest owner(1, model, 0, "a", "b", 1);
    GPU a(5, 4), b(3, 8);
    cache(a, owner, "a b");
    cache(b, owner, "x y");
    take(b, owner);
    b = a;
    CHECK_EQ(b.getBlockSize(), 4u);
    CHECK_EQ(b.availableSlots(), 5u);
    CHECK_EQ(describe(match(b, "a b")), "2 tokens in 0");
    CHECK_EQ(describe(match(b, "x y")), "0 tokens in");
}

TEST(copy_assignment_to_itself_changes_nothing) {
    Model model("gpt", 2);
    GenerativeRequest owner(1, model, 0, "a", "b", 1);
    GPU gpu(5, 4);
    cache(gpu, owner, "a b");
    GPU& alias = gpu;   // a reference, so that the compiler does not warn about the self-assignment
    gpu = alias;
    CHECK_EQ(gpu.availableSlots(), 5u);
    CHECK_EQ(describe(match(gpu, "a b")), "2 tokens in 0");
}

TEST(a_moved_to_gpu_has_the_content_and_the_moved_from_gpu_can_be_destroyed) {
    Model model("gpt", 2);
    GenerativeRequest owner(1, model, 0, "a", "b", 1);
    std::unique_ptr<GPU> source(new GPU(5, 4));
    std::size_t slot = cache(*source, owner, "a b");
    GPU target(std::move(*source));
    source.reset();   // valgrind: the moved-from GPU must be safe to destroy
    CHECK_EQ(target.availableSlots(), 5u);
    CHECK_EQ(describe(match(target, "a b")), "2 tokens in " + std::to_string(slot));
    CHECK_EQ(take(target, owner), 1u);
}

TEST(move_assignment_replaces_the_content_without_leaking) {
    Model model("gpt", 2);
    GenerativeRequest owner(1, model, 0, "a", "b", 1);
    GPU a(5, 4), b(3, 8);
    cache(a, owner, "a b");
    take(b, owner);
    take(b, owner);
    b = std::move(a);
    CHECK_EQ(b.getBlockSize(), 4u);
    CHECK_EQ(b.availableSlots(), 5u);
    CHECK_EQ(describe(match(b, "a b")), "2 tokens in 0");
}

TEST(gpus_can_live_in_a_vector_that_grows) {
    Model model("gpt", 2);
    GenerativeRequest owner(1, model, 0, "a", "b", 1);
    std::vector<GPU> gpus;
    for (int i = 0; i < 20; ++i) {
        gpus.push_back(GPU(5, 4));   // the vector copies or moves the GPUs when it grows
        cache(gpus.back(), owner, "a b");
    }
    for (std::size_t i = 0; i < gpus.size(); ++i) {
        CHECK_EQ(describe(match(gpus[i], "a b")), "2 tokens in 0");
    }
}

TEST(destroying_a_gpu_with_active_idle_and_reserved_blocks_leaks_nothing) {
    Model model("gpt", 2);
    GenerativeRequest owner(1, model, 0, "a", "b", 1);
    {
        GPU gpu(6, 4);
        cache(gpu, owner, "a b");
        take(gpu, owner);
        gpu.reserve(2, owner);
    }   // valgrind: every block was deleted
}

// ===================================================================================== bigger sequences

TEST(many_requests_filling_and_evicting_keep_the_accounting_right) {
    Model model("gpt", 2);
    std::vector<std::unique_ptr<GenerativeRequest> > owners;
    for (int i = 0; i < 6; ++i) {
        owners.push_back(std::unique_ptr<GenerativeRequest>(new GenerativeRequest(i + 1, model, 0, "a", "b", 1)));
    }
    GPU gpu(6, 4);
    // fill all the slots with cached blocks, then take them all again: every slot is evicted exactly once
    for (int i = 0; i < 6; ++i) {
        cache(gpu, *owners[i], "t" + std::to_string(i) + " u");
    }
    CHECK_EQ(gpu.availableSlots(), 6u);
    for (std::size_t i = 0; i < 6; ++i) {
        CHECK_EQ(take(gpu, *owners[i]), i);   // 0, 1, 2, ... in the order of the slots
        CHECK_EQ(gpu.availableSlots(), 5u - i);
    }
    for (int i = 0; i < 6; ++i) {
        CHECK_MATCH(gpu, "t" + std::to_string(i) + " u", "0 tokens in");   // all the old keys are gone
    }
}

int main() {
    return mini::runAll();
}
