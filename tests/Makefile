# Test Makefile. Not part of the submission, and separate from the root Makefile.
#
#   make -C tests memory_block        build and run the MemoryBlock tests
#   make -C tests valgrind_memory_block   same, under valgrind (inside the dev container)
#   make -C tests request             build and run the Request tests (they use a fake GPU)
#   make -C tests valgrind_request    same, under valgrind
#
# Each test is linked against the object files that the ROOT Makefile builds in
# ../bin (never Main.o, which has its own main). To add a test for a new class:
# add a rule in the root Makefile for its .o, then copy the memory_block rules below
# and list the objects that test needs.
CXX = g++
CXXFLAGS = -Wall -Wextra -std=c++11 -g -I../include -I.
BIN = ../bin

.PHONY: memory_block valgrind_memory_block request valgrind_request FORCE

FORCE:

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

# --- Request, GenerativeRequest, EmbeddingRequest ---------------------------------
# The requests call the GPU, which is written in Phase 3. test_request.cpp defines a FAKE GPU (that is what
# -DFAKE_GPU is for), so these tests do not link GPU.o. When the real GPU exists, remove -DFAKE_GPU, link
# GPU.o and its objects, and delete the fake from test_request.cpp.
# The objects are rebuilt through the root Makefile every time (FORCE), so an edited source is never missed.
REQUEST_OBJS = $(BIN)/Request.o $(BIN)/GenerativeRequest.o $(BIN)/EmbeddingRequest.o $(BIN)/Model.o

$(REQUEST_OBJS): $(BIN)/%.o: FORCE
	$(MAKE) -C .. bin/$*.o

$(BIN)/test_request: test_request.cpp mini_test.h $(REQUEST_OBJS)
	$(CXX) $(CXXFLAGS) -DFAKE_GPU test_request.cpp $(REQUEST_OBJS) -o $@

request: $(BIN)/test_request
	$(BIN)/test_request

valgrind_request: $(BIN)/test_request
	valgrind --leak-check=full --show-reachable=yes --error-exitcode=1 $(BIN)/test_request
