# Test Makefile. Not part of the submission, and separate from the root Makefile.
#
#   make -C tests memory_block          the MemoryBlock tests
#   make -C tests gpu                   the GPU tests
#   make -C tests policy                the scheduling policy tests
#   make -C tests server                the Server tests (integration, scenarios, copy/move, random simulations)
#   make -C tests e2e                   build bin/server and run it on every tests/e2e/*.json (compare with *.expected)
#   make -C tests all_tests             all of the above
#   make -C tests valgrind_<name>       the same under valgrind (inside the dev container), for example
#                                       valgrind_server, valgrind_e2e, valgrind_all
#
# Every unit test is linked against the object files that the ROOT Makefile builds in ../bin (never Main.o, which
# has its own main). A test that needs a source file that does not exist yet fails to build: for example
# "No rule to make target bin/GPU.o". That is the red part of test-driven development. To add a source file to the
# tests: add its rule to the root Makefile, and put its name in the lists below.
CXX = g++
CXXFLAGS = -Wall -Wextra -std=c++11 -g -I../include -I.
BIN = ../bin
VALGRIND = valgrind --leak-check=full --show-reachable=yes --error-exitcode=1

ALL_OBJS = $(BIN)/Request.o $(BIN)/GenerativeRequest.o $(BIN)/EmbeddingRequest.o $(BIN)/Model.o \
           $(BIN)/MemoryBlock.o $(BIN)/GPU.o $(BIN)/SchedulingPolicy.o $(BIN)/Server.o \
           $(BIN)/ServerPrinter.o

MEMORY_BLOCK_OBJS = $(BIN)/MemoryBlock.o
GPU_OBJS = $(BIN)/GPU.o $(BIN)/MemoryBlock.o $(BIN)/Request.o $(BIN)/GenerativeRequest.o $(BIN)/EmbeddingRequest.o $(BIN)/Model.o
POLICY_OBJS = $(BIN)/SchedulingPolicy.o $(GPU_OBJS)
SERVER_OBJS = $(BIN)/Server.o $(BIN)/ServerPrinter.o $(POLICY_OBJS)

.PHONY: memory_block gpu policy server e2e all_tests \
        valgrind_memory_block valgrind_gpu valgrind_policy valgrind_server valgrind_e2e valgrind_all \
        FORCE

FORCE:

# The objects are built by the root Makefile, every time (FORCE), so an edited source is never missed.
$(ALL_OBJS): $(BIN)/%.o: FORCE
	$(MAKE) -C .. bin/$*.o

# --- MemoryBlock ------------------------------------------------------------------------------------------
$(BIN)/test_memory_block: test_memory_block.cpp mini_test.h $(MEMORY_BLOCK_OBJS)
	$(CXX) $(CXXFLAGS) test_memory_block.cpp $(MEMORY_BLOCK_OBJS) -o $@

memory_block: $(BIN)/test_memory_block
	$(BIN)/test_memory_block

valgrind_memory_block: $(BIN)/test_memory_block
	$(VALGRIND) $(BIN)/test_memory_block

# --- GPU ----------------------------------------------------------------------------------------------------
$(BIN)/test_gpu: test_gpu.cpp mini_test.h $(GPU_OBJS)
	$(CXX) $(CXXFLAGS) test_gpu.cpp $(GPU_OBJS) -o $@

gpu: $(BIN)/test_gpu
	$(BIN)/test_gpu

valgrind_gpu: $(BIN)/test_gpu
	$(VALGRIND) $(BIN)/test_gpu

# --- Scheduling policies --------------------------------------------------------------------------------------
$(BIN)/test_policy: test_policy.cpp mini_test.h $(POLICY_OBJS)
	$(CXX) $(CXXFLAGS) test_policy.cpp $(POLICY_OBJS) -o $@

policy: $(BIN)/test_policy
	$(BIN)/test_policy

valgrind_policy: $(BIN)/test_policy
	$(VALGRIND) $(BIN)/test_policy

# --- Server (the tests read tests/e2e/*, so they run from this directory) ----------------------------------------
$(BIN)/test_server: test_server.cpp mini_test.h $(SERVER_OBJS)
	$(CXX) $(CXXFLAGS) test_server.cpp $(SERVER_OBJS) -o $@

server: $(BIN)/test_server
	$(BIN)/test_server

valgrind_server: $(BIN)/test_server
	$(VALGRIND) $(BIN)/test_server

# --- End to end: the real program --------------------------------------------------------------------------------
e2e:
	$(MAKE) -C .. bin/server
	./run_e2e.sh

valgrind_e2e:
	$(MAKE) -C .. bin/server
	./run_e2e.sh valgrind

# --- Everything --------------------------------------------------------------------------------------------------
all_tests: memory_block gpu policy server e2e

valgrind_all: valgrind_memory_block valgrind_gpu valgrind_policy valgrind_server valgrind_e2e
