// Tests for MemoryBlock, KVBlock and EmbeddingWorkspace (PDF section 4.4.4).
// Written before the implementation (TDD): they fail until src/MemoryBlock.cpp exists.
// Run them under valgrind too: many of these tests are really about memory ownership.
#include <cstddef>
#include <type_traits>
#include <utility>
#include <vector>

#include "MemoryBlock.h"
#include "mini_test.h"

// MemoryBlock's fields are protected, so the tests look at them through a
// subclass. The subclass adds nothing else: its copy and move constructors are
// the compiler-made ones, which call the ones of KVBlock and MemoryBlock.
class KVProbe : public KVBlock {
public:
    explicit KVProbe(std::size_t n) : KVBlock(n) {}
    std::size_t sizeField() const { return size; }
    int refs() const { return refCount; }
    const int* raw() const { return data; }
};

class WorkspaceProbe : public EmbeddingWorkspace {
public:
    explicit WorkspaceProbe(std::size_t n) : EmbeddingWorkspace(n) {}
    int refs() const { return refCount; }
};

static void fill(MemoryBlock& block, std::size_t n, int start) {
    for (std::size_t i = 0; i < n; ++i) block.writeToBlock(i, start + static_cast<int>(i));
}

static bool holds(const MemoryBlock& block, std::size_t n, int start) {
    for (std::size_t i = 0; i < n; ++i)
        if (block.readFromBlock(i) != start + static_cast<int>(i)) return false;
    return true;
}

// ---------------------------------------------------------------- construction

TEST(new_block_is_all_zeros) {
    KVProbe block(8);
    for (std::size_t i = 0; i < 8; ++i) CHECK_EQ(block.readFromBlock(i), 0);
}

TEST(new_block_remembers_its_size) {
    KVProbe block(8);
    CHECK_EQ(block.sizeField(), static_cast<std::size_t>(8));
}

TEST(new_block_has_a_data_array) {
    KVProbe block(8);
    CHECK(block.raw() != nullptr);
}

TEST(new_block_has_ref_count_zero) {
    KVProbe kv(4);
    WorkspaceProbe workspace(4);
    CHECK_EQ(kv.refs(), 0);
    CHECK_EQ(workspace.refs(), 0);
}

TEST(block_of_size_one_works) {
    KVProbe block(1);
    CHECK_EQ(block.readFromBlock(0), 0);
    block.writeToBlock(0, 7);
    CHECK_EQ(block.readFromBlock(0), 7);
}

TEST(workspace_is_all_zeros_too) {
    EmbeddingWorkspace block(5);
    for (std::size_t i = 0; i < 5; ++i) CHECK_EQ(block.readFromBlock(i), 0);
}

// ------------------------------------------------------------- read and write

TEST(write_then_read_returns_the_value) {
    KVProbe block(8);
    block.writeToBlock(3, 42);
    CHECK_EQ(block.readFromBlock(3), 42);
}

TEST(write_changes_only_its_own_offset) {
    KVProbe block(8);
    block.writeToBlock(3, 42);
    for (std::size_t i = 0; i < 8; ++i)
        if (i != 3) CHECK_EQ(block.readFromBlock(i), 0);
}

TEST(first_and_last_offsets_work) {
    KVProbe block(8);
    block.writeToBlock(0, 11);
    block.writeToBlock(7, 99);
    CHECK_EQ(block.readFromBlock(0), 11);
    CHECK_EQ(block.readFromBlock(7), 99);
}

TEST(write_overwrites_the_old_value) {
    KVProbe block(4);
    block.writeToBlock(2, 5);
    block.writeToBlock(2, 6);
    CHECK_EQ(block.readFromBlock(2), 6);
}

TEST(negative_and_extreme_values_are_stored) {
    KVProbe block(4);
    block.writeToBlock(0, -1000);
    block.writeToBlock(1, 2147483647);
    block.writeToBlock(2, -2147483647 - 1);
    CHECK_EQ(block.readFromBlock(0), -1000);
    CHECK_EQ(block.readFromBlock(1), 2147483647);
    CHECK_EQ(block.readFromBlock(2), -2147483647 - 1);
}

TEST(a_whole_block_can_be_filled_and_read_back) {
    KVProbe block(16);
    fill(block, 16, 100);
    CHECK(holds(block, 16, 100));
}

TEST(two_blocks_do_not_share_data) {
    KVProbe a(4);
    KVProbe b(4);
    a.writeToBlock(0, 1);
    b.writeToBlock(0, 2);
    CHECK_EQ(a.readFromBlock(0), 1);
    CHECK_EQ(b.readFromBlock(0), 2);
    CHECK(a.raw() != b.raw());
}

// ------------------------------------------------------- reference counting

TEST(acquire_increases_the_ref_count) {
    KVProbe block(4);
    block.acquire();
    CHECK_EQ(block.refs(), 1);
    block.acquire();
    CHECK_EQ(block.refs(), 2);
}

TEST(release_decreases_the_ref_count) {
    KVProbe block(4);
    block.acquire();
    block.acquire();
    block.release();
    CHECK_EQ(block.refs(), 1);
    block.release();
    CHECK_EQ(block.refs(), 0);
}

TEST(kv_block_is_kept_cached_when_idle) {
    KVProbe block(4);
    CHECK(block.onLastRelease() == IdleAction::KeepCached);
}

TEST(workspace_is_destroyed_when_idle) {
    WorkspaceProbe block(4);
    CHECK(block.onLastRelease() == IdleAction::Destroy);
}

TEST(last_release_of_a_kv_block_returns_keep_cached) {
    KVProbe block(4);
    block.acquire();
    block.acquire();
    block.release();  // 2 -> 1: nobody should look at this return value
    CHECK(block.release() == IdleAction::KeepCached);  // 1 -> 0
}

TEST(last_release_of_a_workspace_returns_destroy) {
    WorkspaceProbe block(4);
    block.acquire();
    CHECK(block.release() == IdleAction::Destroy);
}

// ----------------------------------------------------------- class properties

TEST(memory_block_is_abstract) {
    CHECK(std::is_abstract<MemoryBlock>::value);
    CHECK(!std::is_abstract<KVBlock>::value);
    CHECK(!std::is_abstract<EmbeddingWorkspace>::value);
}

// The GPU deletes blocks through a MemoryBlock*, so without this, only the base
// destructor runs and the derived part of the object is not destroyed properly.
TEST(memory_block_has_a_virtual_destructor) {
    CHECK(std::has_virtual_destructor<MemoryBlock>::value);
}

TEST(delete_through_a_base_pointer_is_safe) {
    MemoryBlock* kv = new KVBlock(8);
    MemoryBlock* workspace = new EmbeddingWorkspace(8);
    kv->writeToBlock(0, 1);
    workspace->writeToBlock(0, 2);
    delete kv;         // valgrind: no leak, no invalid free
    delete workspace;
}

TEST(a_vector_of_base_pointers_can_hold_both_kinds) {
    std::vector<MemoryBlock*> memory;
    memory.push_back(new KVBlock(4));
    memory.push_back(new EmbeddingWorkspace(4));
    memory.push_back(nullptr);  // an empty slot
    CHECK(memory[0]->onLastRelease() == IdleAction::KeepCached);
    CHECK(memory[1]->onLastRelease() == IdleAction::Destroy);
    for (std::size_t i = 0; i < memory.size(); ++i) delete memory[i];  // deleting nullptr is fine
}

// ------------------------------------------------------------ copy constructor

TEST(copy_constructor_copies_size_and_values) {
    KVProbe original(8);
    fill(original, 8, 10);
    KVProbe copy(original);
    CHECK_EQ(copy.sizeField(), static_cast<std::size_t>(8));
    CHECK(holds(copy, 8, 10));
}

TEST(copy_constructor_allocates_its_own_array) {
    KVProbe original(8);
    KVProbe copy(original);
    CHECK(copy.raw() != nullptr);
    CHECK(copy.raw() != original.raw());  // sharing the array would be a double delete[]
}

TEST(copy_is_independent_from_the_original) {
    KVProbe original(8);
    fill(original, 8, 10);
    KVProbe copy(original);
    original.writeToBlock(0, -5);
    CHECK_EQ(copy.readFromBlock(0), 10);
    copy.writeToBlock(1, -6);
    CHECK_EQ(original.readFromBlock(1), 11);
}

TEST(copy_constructor_resets_ref_count_to_zero) {
    KVProbe original(4);
    original.acquire();
    original.acquire();
    KVProbe copy(original);
    CHECK_EQ(copy.refs(), 0);
    CHECK_EQ(original.refs(), 2);  // the original is untouched
}

TEST(copy_survives_the_destruction_of_the_original) {
    KVProbe* original = new KVProbe(4);
    fill(*original, 4, 1);
    KVProbe copy(*original);
    delete original;
    CHECK(holds(copy, 4, 1));
}

// ------------------------------------------------------------ copy assignment

TEST(copy_assignment_copies_values) {
    KVProbe source(8);
    fill(source, 8, 10);
    KVProbe target(8);
    target = source;
    CHECK_EQ(target.sizeField(), static_cast<std::size_t>(8));
    CHECK(holds(target, 8, 10));
}

TEST(copy_assignment_gives_the_target_its_own_array) {
    KVProbe source(8);
    KVProbe target(8);
    target = source;
    CHECK(target.raw() != source.raw());
    source.writeToBlock(0, -1);
    CHECK_EQ(target.readFromBlock(0), 0);
}

TEST(copy_assignment_resets_ref_count_to_zero) {
    KVProbe source(4);
    source.acquire();
    source.acquire();
    KVProbe target(4);
    target.acquire();
    target = source;
    CHECK_EQ(target.refs(), 0);
    CHECK_EQ(source.refs(), 2);
}

TEST(copy_assignment_to_itself_changes_nothing) {
    KVProbe block(4);
    fill(block, 4, 3);
    KVProbe& alias = block;  // a reference, so the compiler does not warn about self-assignment
    block = alias;
    CHECK(block.raw() != nullptr);
    CHECK(holds(block, 4, 3));
}

TEST(copy_assignment_works_between_different_sizes) {
    KVProbe small(2);
    KVProbe big(6);
    fill(big, 6, 20);
    small = big;  // the old array of `small` must be freed: valgrind checks this
    CHECK_EQ(small.sizeField(), static_cast<std::size_t>(6));
    CHECK(holds(small, 6, 20));
}

TEST(copy_assignments_can_be_chained) {
    KVProbe a(4);
    KVProbe b(4);
    KVProbe c(4);
    fill(a, 4, 9);
    c = b = a;
    CHECK(holds(b, 4, 9));
    CHECK(holds(c, 4, 9));
    CHECK(b.raw() != c.raw());
}

// ------------------------------------------------------------ move constructor

TEST(move_constructor_takes_over_the_array) {
    KVProbe source(8);
    fill(source, 8, 30);
    const int* oldArray = source.raw();
    KVProbe target(std::move(source));
    CHECK(target.raw() == oldArray);  // a move steals the array, it does not copy it
    CHECK_EQ(target.sizeField(), static_cast<std::size_t>(8));
    CHECK(holds(target, 8, 30));
}

TEST(moved_from_block_no_longer_owns_the_array) {
    KVProbe source(8);
    KVProbe target(std::move(source));
    CHECK(source.raw() != target.raw());  // otherwise both would delete[] the same array
}  // valgrind: both destructors run here and must be safe

TEST(move_constructor_keeps_the_ref_count_of_the_block) {
    // The block itself moves, so whoever held it still holds it.
    KVProbe source(4);
    source.acquire();
    KVProbe target(std::move(source));
    CHECK_EQ(target.refs(), 1);
}

// ------------------------------------------------------------ move assignment

TEST(move_assignment_takes_over_the_array) {
    KVProbe source(8);
    fill(source, 8, 50);
    const int* oldArray = source.raw();
    KVProbe target(3);
    target = std::move(source);  // the old array of `target` must be freed: valgrind checks this
    CHECK(target.raw() == oldArray);
    CHECK_EQ(target.sizeField(), static_cast<std::size_t>(8));
    CHECK(holds(target, 8, 50));
}

TEST(moved_from_block_after_move_assignment_is_safe_to_destroy) {
    KVProbe source(8);
    KVProbe target(8);
    target = std::move(source);
    CHECK(source.raw() != target.raw());
}

TEST(a_moved_from_block_can_be_assigned_again) {
    KVProbe source(4);
    KVProbe target(std::move(source));
    KVProbe other(4);
    fill(other, 4, 7);
    source = other;  // a moved-from object must still be usable as an assignment target
    CHECK(holds(source, 4, 7));
}

// ----------------------------------------------------------------------- clone

TEST(clone_of_a_kv_block_is_a_kv_block) {
    KVBlock original(4);
    MemoryBlock* copy = original.clone();
    CHECK(copy != nullptr);
    CHECK(copy->onLastRelease() == IdleAction::KeepCached);
    delete copy;
}

TEST(clone_of_a_workspace_is_a_workspace) {
    EmbeddingWorkspace original(4);
    MemoryBlock* copy = original.clone();
    CHECK(copy != nullptr);
    CHECK(copy->onLastRelease() == IdleAction::Destroy);
    delete copy;
}

TEST(clone_keeps_the_concrete_type_through_a_base_pointer) {
    MemoryBlock* kv = new KVBlock(4);
    MemoryBlock* workspace = new EmbeddingWorkspace(4);
    MemoryBlock* kvCopy = kv->clone();
    MemoryBlock* workspaceCopy = workspace->clone();
    CHECK(kvCopy->onLastRelease() == IdleAction::KeepCached);
    CHECK(workspaceCopy->onLastRelease() == IdleAction::Destroy);
    delete kv;
    delete workspace;
    delete kvCopy;
    delete workspaceCopy;
}

TEST(clone_copies_the_values) {
    KVBlock original(8);
    fill(original, 8, 70);
    MemoryBlock* copy = original.clone();
    CHECK(holds(*copy, 8, 70));
    delete copy;
}

TEST(clone_is_independent_from_the_original) {
    KVBlock original(8);
    fill(original, 8, 70);
    MemoryBlock* copy = original.clone();
    original.writeToBlock(0, -1);
    CHECK_EQ(copy->readFromBlock(0), 70);
    copy->writeToBlock(1, -2);
    CHECK_EQ(original.readFromBlock(1), 71);
    delete copy;
}

TEST(clone_survives_the_destruction_of_the_original) {
    MemoryBlock* original = new KVBlock(4);
    fill(*original, 4, 5);
    MemoryBlock* copy = original->clone();
    delete original;
    CHECK(holds(*copy, 4, 5));
    delete copy;
}

TEST(clone_of_a_clone_works) {
    KVBlock original(4);
    fill(original, 4, 2);
    MemoryBlock* first = original.clone();
    MemoryBlock* second = first->clone();
    delete first;
    CHECK(holds(*second, 4, 2));
    delete second;
}

int main() { return mini::runAll(); }
