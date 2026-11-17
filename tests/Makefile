# Test Makefile. Not part of the submission, and separate from the root Makefile.
#
#   make -C tests memory_block        build and run the MemoryBlock tests
#   make -C tests valgrind_memory_block   same, under valgrind (inside the dev container)
#
# Each test is linked against the object files that the ROOT Makefile builds in
# ../bin (never Main.o, which has its own main). To add a test for a new class:
# add a rule in the root Makefile for its .o, then copy the memory_block rules below
# and list the objects that test needs.
CXX = g++
CXXFLAGS = -Wall -Wextra -std=c++11 -g -I../include -I.
BIN = ../bin

.PHONY: memory_block valgrind_memory_block

# --- MemoryBlock ------------------------------------------------------------
# The root Makefile needs a rule for bin/MemoryBlock.o (and src/MemoryBlock.cpp must exist).
MEMORY_BLOCK_OBJS = $(BIN)/MemoryBlock.o

$(BIN)/MemoryBlock.o:
	$(MAKE) -C .. bin/MemoryBlock.o

$(BIN)/test_memory_block: test_memory_block.cpp mini_test.h $(MEMORY_BLOCK_OBJS)
	$(CXX) $(CXXFLAGS) test_memory_block.cpp $(MEMORY_BLOCK_OBJS) -o $@

memory_block: $(BIN)/test_memory_block
	$(BIN)/test_memory_block

valgrind_memory_block: $(BIN)/test_memory_block
	valgrind --leak-check=full --show-reachable=yes --error-exitcode=1 $(BIN)/test_memory_block
