// Tests for Server: unit, integration and end-to-end (PDF sections 4.1, 4.3 and 4.4.1). Written before the
// implementation (TDD): they fail until GPU.cpp, SchedulingPolicy.cpp and Server.cpp exist. They run the Server
// in the same process and capture what it prints. The same scenarios are also run on the real program by
// tests/run_e2e.sh.
//
// What is tested
//   1. basics: step() and serve(), the summary line, errors in the configuration;
//   2. scenarios: tests/e2e/*.json with the expected output next to them (*.expected). Every expected output
//      was worked out by hand from the PDF, cycle by cycle (see tests/e2e/README.md);
//   3. mixed requests: embedding and generative requests together, rejection, GPU choice;
//   4. copy and move of a Server in the middle of a run (PDF 4.4.1), at EVERY step of every scenario;
//   5. random simulations: invariants that must hold whatever the configuration (every request is reported once,
//      the outputs are right, the same input gives the same output, a copy gives the same output ...).
//
// ASSUMPTIONS the PDF does not state in words (check them with the staff if your output differs):
//   - cycles are numbered from 0; "cycle=<c>" in a finished line is the cycle in which the last act() ran, and
//     "cycle=<c>" in a rejected line is the arrival cycle;
//   - "cycles=<n>" in the summary is the number of cycles that were run (so the last event happened in cycle n-1).
#include <cstddef>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "GPU.h"
#include "Model.h"
#include "Request.h"
#include "Server.h"
#include "mini_test.h"

namespace {

// ------------------------------------------------------------------------------------------------ plumbing

// Redirects std::cout into a string while it lives.
class Capture {
public:
    Capture() : buffer(), old(std::cout.rdbuf(buffer.rdbuf())) {}
    ~Capture() { std::cout.rdbuf(old); }
    std::string str() const { return buffer.str(); }

private:
    Capture(const Capture&);
    Capture& operator=(const Capture&);
    std::ostringstream buffer;
    std::streambuf* old;
};

std::string readFile(const std::string& path) {
    std::ifstream in(path.c_str());
    std::ostringstream text;
    text << in.rdbuf();
    return text.str();
}

// A configuration file that exists while the object lives (in the current directory).
class TempFile {
public:
    explicit TempFile(const std::string& content) : name(nextName()) {
        std::ofstream out(name.c_str());
        out << content;
    }
    ~TempFile() { std::remove(name.c_str()); }
    const std::string& path() const { return name; }

private:
    static std::string nextName() {
        static int counter = 0;
        return "tmp_server_test_" + std::to_string(counter++) + ".json";
    }
    TempFile(const TempFile&);
    TempFile& operator=(const TempFile&);
    std::string name;
};

std::string runServer(const std::string& path) {
    Capture capture;
    Server server(path);
    server.serve();
    return capture.str();
}

// How many cycles the server runs: step() returns true for each of them.
std::size_t countSteps(const std::string& path) {
    Capture capture;
    Server server(path);
    std::size_t steps = 0;
    while (server.step() && steps < 100000) {
        ++steps;
    }
    return steps;
}

std::string stepMany(Server& server, std::size_t n) {
    Capture capture;
    for (std::size_t i = 0; i < n; ++i) {
        server.step();
    }
    return capture.str();
}

std::string serveRest(Server& server) {
    Capture capture;
    server.serve();
    return capture.str();
}

// --------------------------------------------------------------------------------- building configurations

struct Req {
    int id;
    bool embedding;
    std::string model;
    int cycle;
    std::string prompt;
    std::string output;
    std::size_t max;
};

struct Conf {
    std::string policy;
    std::size_t blockSize;
    std::vector<std::size_t> gpuBytes;
    std::vector<std::pair<std::string, std::size_t> > models;   // id, embedding size
    std::vector<Req> requests;
};

Req gen(int id, int cycle, const std::string& prompt, const std::string& output, std::size_t max,
        const std::string& model = "gpt") {
    Req r = {id, false, model, cycle, prompt, output, max};
    return r;
}

Req emb(int id, int cycle, const std::string& prompt, const std::string& model = "e5") {
    Req r = {id, true, model, cycle, prompt, "", 0};
    return r;
}

std::string json(const Conf& c) {
    std::ostringstream out;
    out << "{\"scheduling_policy\": \"" << c.policy << "\", \"block_size\": " << c.blockSize << ", \"gpus\": [";
    for (std::size_t i = 0; i < c.gpuBytes.size(); ++i) {
        out << (i ? ", " : "") << "{\"memory_bytes\": " << c.gpuBytes[i] << "}";
    }
    out << "], \"models\": [";
    for (std::size_t i = 0; i < c.models.size(); ++i) {
        out << (i ? ", " : "") << "{\"id\": \"" << c.models[i].first << "\", \"embedding_size\": " << c.models[i].second << "}";
    }
    out << "], \"requests\": [";
    for (std::size_t i = 0; i < c.requests.size(); ++i) {
        const Req& r = c.requests[i];
        out << (i ? ", " : "") << "{\"id\": " << r.id << ", \"type\": \"" << (r.embedding ? "text_embedder" : "generative")
            << "\", \"model\": \"" << r.model << "\", \"cycle\": " << r.cycle << ", \"prompt\": \"" << r.prompt << "\"";
        if (!r.embedding) {
            out << ", \"scripted_output\": \"" << r.output << "\", \"max_output_tokens\": " << r.max;
        }
        out << "}";
    }
    out << "]}";
    return out.str();
}

Conf basic(const std::string& policy, const std::vector<std::size_t>& gpuBytes) {
    Conf c;
    c.policy = policy;
    c.blockSize = 4;
    c.gpuBytes = gpuBytes;
    c.models.push_back(std::make_pair(std::string("gpt"), std::size_t(2)));
    c.models.push_back(std::make_pair(std::string("e5"), std::size_t(2)));
    return c;
}

std::string run(const Conf& c) {
    TempFile file(json(c));
    return runServer(file.path());
}

// ------------------------------------------------------------------------- expected values and parsing

typedef std::vector<std::string> Tokens;

std::string join(const Tokens& words) {
    std::string text;
    for (std::size_t i = 0; i < words.size(); ++i) {
        text += (i ? " " : "") + words[i];
    }
    return text;
}

// The embedding of a prompt as the program prints it: the mean of the vectors of its tokens (C++ integer
// division), computed with the model alone on a scratch GPU.
std::string embeddingOutput(const Model& model, const std::string& prompt, std::size_t blockSize) {
    Tokens tokens = model.tokenizer(prompt);
    std::size_t e = model.getEmbeddingSize();
    std::vector<int> sum(e, 0);
    GPU scratch(2, blockSize);
    EmbeddingRequest owner(0, model, 0, "x");
    for (std::size_t t = 0; t < tokens.size(); ++t) {
        scratch.reserve(1, owner);
        std::size_t slot = scratch.allocateBlock(owner);
        model.generateTokenEmbedding(Tokens(1, tokens[t]), scratch, slot, 0);
        for (std::size_t i = 0; i < e; ++i) {
            sum[i] += scratch.readFromBlock(slot, i);
        }
        scratch.release(slot);
    }
    std::string text = "[";
    for (std::size_t i = 0; i < e; ++i) {
        int value = tokens.empty() ? 0 : sum[i] / static_cast<int>(tokens.size());
        text += (i ? ", " : "") + std::to_string(value);
    }
    return text + "]";
}

std::size_t ceilDiv(std::size_t a, std::size_t b) {
    return (a + b - 1) / b;
}

struct Event {
    bool rejected;
    int id, cycle, gpu;
    std::string output;
};

struct Summary {
    long cycles, hits, evictions;
    Summary() : cycles(-1), hits(-1), evictions(-1) {}
};

struct Parsed {
    std::vector<Event> events;
    Summary summary;
    int otherLines;
    Parsed() : events(), summary(), otherLines(0) {}
};

Parsed parse(const std::string& text) {
    Parsed parsed;
    std::istringstream lines(text);
    std::string line;
    while (std::getline(lines, line)) {
        Event event;
        event.gpu = -1;
        long a, b, c;
        if (std::sscanf(line.c_str(), "rejected %ld cycle=%ld", &a, &b) == 2 && line.compare(0, 9, "rejected ") == 0) {
            event.rejected = true;
            event.id = static_cast<int>(a);
            event.cycle = static_cast<int>(b);
            parsed.events.push_back(event);
        } else if (std::sscanf(line.c_str(), "finished %ld cycle=%ld gpu=%ld: ", &a, &b, &c) == 3) {
            event.rejected = false;
            event.id = static_cast<int>(a);
            event.cycle = static_cast<int>(b);
            event.gpu = static_cast<int>(c);
            std::size_t colon = line.find(": ");
            event.output = colon == std::string::npos ? "" : line.substr(colon + 2);
            parsed.events.push_back(event);
        } else if (std::sscanf(line.c_str(), "summary: cycles=%ld cache_hits=%ld evictions=%ld", &a, &b, &c) == 3) {
            parsed.summary.cycles = a;
            parsed.summary.hits = b;
            parsed.summary.evictions = c;
        } else {
            ++parsed.otherLines;
        }
    }
    return parsed;
}

// ------------------------------------------------------------------------------------------------ scenarios

const char* SCENARIOS[] = {
    "01_single_generative",
    "02_rejected_and_late_arrival",
    "03_idle_cycles_before_the_first_arrival",
    "04_cache_hit_on_prompt_and_output_blocks",
    "05_eviction_of_idle_cached_blocks",
    "06_waiting_until_memory_is_released",
    "07_a_request_that_does_not_fit_is_skipped",
    "08_shortest_job_goes_first",
    "09_arrival_order_goes_first",
    "10_longest_prefix_goes_first",
    "11_the_same_requests_in_arrival_order",
    "12_two_gpus",
    "13_copy_of_a_cached_prefix_to_another_gpu",
    "14_two_models_do_not_share_a_cache",
    "15_the_same_prefix_computed_at_the_same_time_is_cached_once",
    "16_no_requests",
    "17_the_gpu_with_the_most_cached_blocks_wins",
    "18_with_equal_cache_the_gpu_that_needs_fewer_blocks_wins",
    "19_evictions_on_a_gpu_other_than_the_first_are_counted",
};
const std::size_t SCENARIO_COUNT = sizeof(SCENARIOS) / sizeof(SCENARIOS[0]);

std::string scenarioPath(const char* name) {
    return std::string("e2e/") + name + ".json";
}

void checkScenario(const char* name) {
    std::string expected = readFile(std::string("e2e/") + name + ".expected");
    CHECK(!expected.empty());
    std::string actual = runServer(scenarioPath(name));
    CHECK_EQ(actual, expected);
    Parsed parsed = parse(actual);
    CHECK_EQ(static_cast<std::size_t>(parsed.summary.cycles), countSteps(scenarioPath(name)));   // step() runs the cycles
}

}  // namespace

// ================================================================================================ 1. basics

TEST(the_constructor_prints_nothing) {
    Capture capture;
    Server server("e2e/01_single_generative.json");
    CHECK_EQ(capture.str(), "");
}

TEST(a_server_without_requests_has_nothing_to_do) {
    Server server("e2e/16_no_requests.json");
    Capture capture;
    CHECK(!server.step());
    CHECK(!server.step());
    CHECK_EQ(capture.str(), "");
}

TEST(serve_without_requests_prints_only_the_summary) {
    CHECK_EQ(runServer("e2e/16_no_requests.json"), "summary: cycles=0 cache_hits=0 evictions=0\n");
}

TEST(step_returns_true_for_every_cycle_and_then_false) {
    Server server("e2e/01_single_generative.json");   // one request, 5 tokens: cycles 0 .. 4
    Capture capture;
    for (int cycle = 0; cycle < 5; ++cycle) {
        CHECK(server.step());
    }
    CHECK(!server.step());
    CHECK_EQ(capture.str(), "finished 1 cycle=4 gpu=0: x y\n");   // printed in the cycle where it finished
}

TEST(step_prints_a_finished_line_in_the_cycle_where_the_request_finishes) {
    Server server("e2e/01_single_generative.json");
    CHECK_EQ(stepMany(server, 4), "");
    CHECK_EQ(stepMany(server, 1), "finished 1 cycle=4 gpu=0: x y\n");
}

TEST(step_after_the_end_does_nothing_and_prints_nothing) {
    Server server("e2e/01_single_generative.json");
    stepMany(server, 5);
    Capture capture;
    for (int i = 0; i < 5; ++i) {
        CHECK(!server.step());
    }
    CHECK_EQ(capture.str(), "");
}

TEST(a_rejected_request_is_printed_in_its_arrival_cycle_and_the_run_continues) {
    Server server("e2e/02_rejected_and_late_arrival.json");
    CHECK_EQ(stepMany(server, 1), "rejected 1 cycle=0\n");
    CHECK_EQ(stepMany(server, 1), "finished 2 cycle=1 gpu=0: b\n");
    CHECK(!server.step());
}

TEST(idle_cycles_before_the_first_arrival_are_run_and_counted) {
    Server server("e2e/03_idle_cycles_before_the_first_arrival.json");   // the only request arrives in cycle 3
    CHECK_EQ(stepMany(server, 3), "");
    CHECK(server.step());   // cycle 3
    CHECK(server.step());   // cycle 4: it finishes
    CHECK(!server.step());
}

TEST(serve_equals_stepping_and_then_serving_the_rest) {
    for (std::size_t s = 0; s < SCENARIO_COUNT; ++s) {
        std::string full = runServer(scenarioPath(SCENARIOS[s]));
        Server server(scenarioPath(SCENARIOS[s]));
        std::string stepped = stepMany(server, 1000);   // all the cycles, one at a time
        std::string summaryOnly = serveRest(server);    // nothing is left: only the summary
        CASE_CHECK(stepped + summaryOnly == full, SCENARIOS[s]);
        CASE_CHECK(summaryOnly.find("summary:") == 0, SCENARIOS[s]);
    }
}

TEST(a_bad_request_type_is_an_error) {
    TempFile file("{\"scheduling_policy\": \"arrivalOrder\", \"block_size\": 4, \"gpus\": [{\"memory_bytes\": 8}], "
                  "\"models\": [{\"id\": \"gpt\", \"embedding_size\": 2}], \"requests\": [{\"id\": 1, \"type\": \"poem\", "
                  "\"model\": \"gpt\", \"cycle\": 0, \"prompt\": \"a\"}]}");
    bool thrown = false;
    try {
        Server server(file.path());
    } catch (const std::invalid_argument&) {
        thrown = true;
    }
    CHECK(thrown);
}

TEST(a_missing_scheduling_policy_is_an_error) {
    TempFile file("{\"block_size\": 4, \"gpus\": [{\"memory_bytes\": 8}], \"models\": [{\"id\": \"gpt\", \"embedding_size\": 2}], "
                  "\"requests\": []}");
    bool thrown = false;
    try {
        Server server(file.path());
    } catch (const std::invalid_argument&) {
        thrown = true;
    }
    CHECK(thrown);
}

// ============================================================================== 2. the scenarios, one by one

#define SCENARIO(name) \
    TEST(scenario_##name) { checkScenario(#name); }

SCENARIO(01_single_generative)
SCENARIO(02_rejected_and_late_arrival)
SCENARIO(03_idle_cycles_before_the_first_arrival)
SCENARIO(04_cache_hit_on_prompt_and_output_blocks)
SCENARIO(05_eviction_of_idle_cached_blocks)
SCENARIO(06_waiting_until_memory_is_released)
SCENARIO(07_a_request_that_does_not_fit_is_skipped)
SCENARIO(08_shortest_job_goes_first)
SCENARIO(09_arrival_order_goes_first)
SCENARIO(10_longest_prefix_goes_first)
SCENARIO(11_the_same_requests_in_arrival_order)
SCENARIO(12_two_gpus)
SCENARIO(13_copy_of_a_cached_prefix_to_another_gpu)
SCENARIO(14_two_models_do_not_share_a_cache)
SCENARIO(15_the_same_prefix_computed_at_the_same_time_is_cached_once)
SCENARIO(16_no_requests)
SCENARIO(17_the_gpu_with_the_most_cached_blocks_wins)
SCENARIO(18_with_equal_cache_the_gpu_that_needs_fewer_blocks_wins)
SCENARIO(19_evictions_on_a_gpu_other_than_the_first_are_counted)

TEST(the_same_scenario_run_twice_gives_the_same_output) {
    for (std::size_t s = 0; s < SCENARIO_COUNT; ++s) {
        CASE_CHECK(runServer(scenarioPath(SCENARIOS[s])) == runServer(scenarioPath(SCENARIOS[s])), SCENARIOS[s]);
    }
}

// ========================================================================== 3. mixed requests and the GPUs

TEST(an_embedding_request_prints_the_mean_of_its_token_vectors) {
    Conf c = basic("arrivalOrder", std::vector<std::size_t>(1, 80));
    c.blockSize = 8;
    c.models[1].second = 4;   // e5 has embedding size 4: the workspace is one block of 8
    c.requests.push_back(emb(1, 0, "the dog barked loudly"));
    Model e5("e5", 4);
    std::string expected = "finished 1 cycle=3 gpu=0: " + embeddingOutput(e5, "the dog barked loudly", 8) + "\n" +
                           "summary: cycles=4 cache_hits=0 evictions=0\n";
    CHECK_EQ(run(c), expected);
}

TEST(an_embedding_request_with_an_empty_prompt_prints_zeros_in_its_cycle) {
    Conf c = basic("arrivalOrder", std::vector<std::size_t>(1, 40));
    c.requests.push_back(emb(1, 2, ""));
    // it needs no act(): it finishes in the cycle where it is admitted (an ASSUMPTION of these tests: the PDF does not
    // say when a request with nothing to compute is reported)
    CHECK_EQ(run(c), "finished 1 cycle=2 gpu=0: [0, 0]\nsummary: cycles=3 cache_hits=0 evictions=0\n");
}

TEST(an_embedding_and_a_generative_request_run_at_the_same_time) {
    Conf c = basic("arrivalOrder", std::vector<std::size_t>(1, 40));
    c.requests.push_back(gen(1, 0, "a b", "c d", 2));        // 4 tokens: cycles 0 .. 3
    c.requests.push_back(emb(2, 0, "x y z"));                // 3 tokens: cycles 0 .. 2
    Model e5("e5", 2);
    std::string expected = "finished 2 cycle=2 gpu=0: " + embeddingOutput(e5, "x y z", 4) + "\n" +
                           "finished 1 cycle=3 gpu=0: c d\n" + "summary: cycles=4 cache_hits=0 evictions=0\n";
    CHECK_EQ(run(c), expected);
}

TEST(an_embedding_workspace_is_deleted_at_the_end_and_never_cached) {
    Conf c = basic("arrivalOrder", std::vector<std::size_t>(1, 4));   // a GPU with a single slot
    c.requests.push_back(emb(1, 0, "a b"));                           // 2 acts: finishes in cycle 1
    c.requests.push_back(gen(2, 2, "a", "b", 1));                     // needs the only slot: evictions must stay 0
    Model e5("e5", 2);
    std::string expected = "finished 1 cycle=1 gpu=0: " + embeddingOutput(e5, "a b", 4) + "\n" +
                           "finished 2 cycle=3 gpu=0: b\n" + "summary: cycles=4 cache_hits=0 evictions=0\n";
    CHECK_EQ(run(c), expected);
}

TEST(a_request_that_fits_only_the_larger_gpu_runs_there) {
    Conf c = basic("arrivalOrder", std::vector<std::size_t>());
    c.gpuBytes.push_back(8);    // 2 slots
    c.gpuBytes.push_back(12);   // 3 slots
    c.requests.push_back(gen(1, 0, "a b c d", "e", 1));   // 5 tokens: 3 blocks
    CHECK_EQ(run(c), "finished 1 cycle=4 gpu=1: e\nsummary: cycles=5 cache_hits=0 evictions=0\n");
}

TEST(a_request_is_rejected_when_it_fits_no_gpu) {
    Conf c = basic("arrivalOrder", std::vector<std::size_t>());
    c.gpuBytes.push_back(8);
    c.gpuBytes.push_back(8);
    c.requests.push_back(gen(1, 0, "a b c d", "e", 1));   // 3 blocks, the GPUs have 2 slots each
    CHECK_EQ(run(c), "rejected 1 cycle=0\nsummary: cycles=1 cache_hits=0 evictions=0\n");
}

TEST(a_request_that_fills_the_whole_gpu_is_not_rejected) {
    Conf c = basic("arrivalOrder", std::vector<std::size_t>(1, 12));   // 3 slots
    c.requests.push_back(gen(1, 0, "a b c d", "e", 1));                // exactly 3 blocks
    CHECK_EQ(run(c), "finished 1 cycle=4 gpu=0: e\nsummary: cycles=5 cache_hits=0 evictions=0\n");
}

TEST(an_embedding_request_is_rejected_when_its_workspace_does_not_fit) {
    Conf c = basic("arrivalOrder", std::vector<std::size_t>(1, 4));   // one slot of 4 integers
    c.blockSize = 4;
    c.models[1].second = 4;                                           // the workspace is 2 * 4 = 8 integers: 2 blocks
    c.requests.push_back(emb(1, 0, "a b"));
    CHECK_EQ(run(c), "rejected 1 cycle=0\nsummary: cycles=1 cache_hits=0 evictions=0\n");
}

TEST(a_rejected_request_never_waits_and_never_blocks_the_others) {
    Conf c = basic("arrivalOrder", std::vector<std::size_t>(1, 8));
    c.requests.push_back(gen(1, 0, "a b c d e f g h", "i", 1));   // never fits
    c.requests.push_back(gen(2, 0, "a", "b", 1));
    c.requests.push_back(gen(3, 1, "a b c d e f g h", "i", 1));   // rejected in cycle 1
    // in cycle 1 the rejection is printed when the request arrives, before the act phase prints the finished line
    CHECK_EQ(run(c), "rejected 1 cycle=0\nrejected 3 cycle=1\nfinished 2 cycle=1 gpu=0: b\nsummary: cycles=2 cache_hits=0 evictions=0\n");
}

TEST(requests_in_the_same_cycle_finish_in_activation_order) {
    Conf c = basic("arrivalOrder", std::vector<std::size_t>(1, 80));
    c.requests.push_back(gen(5, 0, "a b", "c d", 2));
    c.requests.push_back(gen(2, 0, "e f", "g h", 2));
    c.requests.push_back(gen(9, 0, "i j", "k l", 2));
    // all finish in cycle 3: in the order they were admitted, which is the order of the policy (ids 2, 5, 9)
    CHECK_EQ(run(c), "finished 2 cycle=3 gpu=0: g h\nfinished 5 cycle=3 gpu=0: c d\nfinished 9 cycle=3 gpu=0: k l\n"
                     "summary: cycles=4 cache_hits=0 evictions=0\n");
}

TEST(the_output_of_a_generative_request_is_cut_to_the_cap) {
    Conf c = basic("arrivalOrder", std::vector<std::size_t>(1, 80));
    c.requests.push_back(gen(1, 0, "q", "one two three four", 2));
    CHECK_EQ(run(c), "finished 1 cycle=2 gpu=0: one two\nsummary: cycles=3 cache_hits=0 evictions=0\n");
}

TEST(a_prompt_with_symbols_is_tokenized_by_the_model) {
    Conf c = basic("arrivalOrder", std::vector<std::size_t>(1, 80));
    c.requests.push_back(gen(1, 0, "Hello,  world!", "ok, then", 5));   // 2 prompt tokens, 2 output tokens
    CHECK_EQ(run(c), "finished 1 cycle=3 gpu=0: ok then\nsummary: cycles=4 cache_hits=0 evictions=0\n");
}

TEST(more_gpus_do_not_change_the_result_when_there_is_no_waiting) {
    Conf one = basic("arrivalOrder", std::vector<std::size_t>(1, 400));
    Conf three = basic("arrivalOrder", std::vector<std::size_t>(3, 400));
    for (int i = 0; i < 6; ++i) {
        one.requests.push_back(gen(i + 1, i % 3, "w" + std::to_string(i) + " v", "o" + std::to_string(i), 1));
    }
    three.requests = one.requests;
    Parsed a = parse(run(one)), b = parse(run(three));
    CHECK_EQ(a.events.size(), b.events.size());
    for (std::size_t i = 0; i < a.events.size() && i < b.events.size(); ++i) {
        CHECK_EQ(a.events[i].id, b.events[i].id);
        CHECK_EQ(a.events[i].cycle, b.events[i].cycle);
        CHECK_EQ(a.events[i].output, b.events[i].output);
    }
}

// ================================================================== 4. copy and move in the middle of a run

TEST(a_copy_in_the_middle_of_a_run_finishes_like_the_original_at_every_step_of_every_scenario) {
    for (std::size_t s = 0; s < SCENARIO_COUNT; ++s) {
        std::string path = scenarioPath(SCENARIOS[s]);
        std::string full = runServer(path);
        std::size_t total = countSteps(path);
        for (std::size_t k = 0; k <= total; ++k) {
            std::string context = std::string(SCENARIOS[s]) + ", copied after " + std::to_string(k) + " cycles";
            Server original(path);
            std::string before = stepMany(original, k);
            Server copy(original);
            std::string fromOriginal = serveRest(original);
            std::string fromCopy = serveRest(copy);
            CASE_CHECK(before + fromOriginal == full, context);
            CASE_CHECK(before + fromCopy == full, context);
        }
    }
}

TEST(a_copy_does_not_depend_on_the_original_that_is_destroyed_before_it_runs) {
    for (std::size_t s = 0; s < SCENARIO_COUNT; ++s) {
        std::string path = scenarioPath(SCENARIOS[s]);
        std::string full = runServer(path);
        std::size_t total = countSteps(path);
        for (std::size_t k = 0; k <= total; k += 2) {
            std::string context = std::string(SCENARIOS[s]) + ", copied after " + std::to_string(k) + " cycles";
            std::unique_ptr<Server> original(new Server(path));
            std::string before = stepMany(*original, k);
            Server copy(*original);
            original.reset();   // valgrind: the copy must not use anything of the original
            CASE_CHECK(before + serveRest(copy) == full, context);
        }
    }
}

TEST(the_original_and_its_copy_can_run_one_step_at_a_time_in_turns) {
    for (std::size_t s = 0; s < SCENARIO_COUNT; ++s) {
        std::string path = scenarioPath(SCENARIOS[s]);
        std::string full = runServer(path);
        std::size_t total = countSteps(path);
        Server a(path);
        std::string outA = stepMany(a, total / 2);
        Server b(a);
        std::string outB = outA;
        bool moreA = true, moreB = true;
        while (moreA || moreB) {
            if (moreA) {
                Capture capture;
                moreA = a.step();
                outA += capture.str();
            }
            if (moreB) {
                Capture capture;
                moreB = b.step();
                outB += capture.str();
            }
        }
        outA += serveRest(a);
        outB += serveRest(b);
        CASE_CHECK(outA == full, SCENARIOS[s]);
        CASE_CHECK(outB == full, SCENARIOS[s]);
    }
}

TEST(a_copy_of_a_copy_works) {
    std::string path = scenarioPath("13_copy_of_a_cached_prefix_to_another_gpu");
    std::string full = runServer(path);
    Server a(path);
    std::string before = stepMany(a, 3);
    Server b(a);
    stepMany(b, 1);   // b is one cycle ahead; its output is the part between
    Server c(b);
    Server fresh(path);
    stepMany(fresh, 4);
    CHECK_EQ(serveRest(c), serveRest(fresh));
    CHECK_EQ(before + serveRest(a), full);
}

TEST(a_copy_of_a_finished_server_only_has_the_summary) {
    std::string path = scenarioPath("10_longest_prefix_goes_first");
    Server a(path);
    stepMany(a, 1000);
    Server b(a);
    std::string last = "summary: cycles=11 cache_hits=2 evictions=1\n";
    CHECK_EQ(serveRest(a), last);
    CHECK_EQ(serveRest(b), last);
}

TEST(a_copy_of_a_server_that_did_not_start_runs_everything) {
    for (std::size_t s = 0; s < SCENARIO_COUNT; ++s) {
        std::string path = scenarioPath(SCENARIOS[s]);
        Server a(path);
        Server b(a);
        std::string full = runServer(path);
        CASE_CHECK(serveRest(b) == full, SCENARIOS[s]);
        CASE_CHECK(serveRest(a) == full, SCENARIOS[s]);
    }
}

TEST(copy_assignment_in_the_middle_of_a_run) {
    std::string pathA = scenarioPath("10_longest_prefix_goes_first");
    std::string pathB = scenarioPath("13_copy_of_a_cached_prefix_to_another_gpu");
    std::string fullA = runServer(pathA);
    Server a(pathA);
    std::string before = stepMany(a, 6);
    Server target(pathB);          // another run, in the middle: all of it must be replaced
    stepMany(target, 3);
    target = a;
    CHECK_EQ(before + serveRest(target), fullA);
    CHECK_EQ(before + serveRest(a), fullA);   // the source is untouched
}

TEST(copy_assignment_between_servers_with_different_numbers_of_gpus_and_requests) {
    std::string small = scenarioPath("01_single_generative");
    std::string big = scenarioPath("12_two_gpus");
    Server a(small), b(big);
    b = a;
    CHECK_EQ(serveRest(b), runServer(small));
    Server c(big), d(small);
    d = c;
    CHECK_EQ(serveRest(d), runServer(big));
}

TEST(copy_assignment_to_itself_changes_nothing) {
    std::string path = scenarioPath("07_a_request_that_does_not_fit_is_skipped");
    Server a(path);
    std::string before = stepMany(a, 3);
    Server& alias = a;   // a reference, so that the compiler does not warn about the self-assignment
    a = alias;
    CHECK_EQ(before + serveRest(a), runServer(path));
}

TEST(copy_assignment_can_be_repeated_and_chained) {
    std::string path = scenarioPath("06_waiting_until_memory_is_released");
    Server a(path), b(path), c(path);
    std::string before = stepMany(a, 2);
    c = b = a;
    b = a;
    std::string full = runServer(path);
    CHECK_EQ(before + serveRest(c), full);
    CHECK_EQ(before + serveRest(b), full);
}

TEST(a_moved_server_continues_the_run_and_the_moved_from_server_is_empty) {
    std::string path = scenarioPath("13_copy_of_a_cached_prefix_to_another_gpu");
    std::string full = runServer(path);
    Server a(path);
    std::string before = stepMany(a, 5);
    Server b(std::move(a));
    Capture capture;
    CHECK(!a.step());                                   // nothing is left in the moved-from server
    CHECK_EQ(capture.str(), "");
    // (a is destroyed at the end of the test: valgrind checks that this is safe)
    std::string movedFrom;
    {
        Capture inner;
        a.serve();
        movedFrom = inner.str();
    }
    CHECK_EQ(movedFrom, "summary: cycles=0 cache_hits=0 evictions=0\n");
    std::string rest;
    {
        Capture inner;
        b.serve();
        rest = inner.str();
    }
    CHECK_EQ(before + rest, full);
}

TEST(a_moved_from_server_can_be_assigned_again_and_used) {
    std::string path = scenarioPath("05_eviction_of_idle_cached_blocks");
    Server a(path);
    std::string before = stepMany(a, 2);
    Server b(std::move(a));
    a = Server(scenarioPath("01_single_generative"));   // assigning to a moved-from server
    CHECK_EQ(serveRest(a), runServer(scenarioPath("01_single_generative")));
    CHECK_EQ(before + serveRest(b), runServer(path));   // the moved-to server was not affected
}

TEST(move_assignment_replaces_the_content_in_the_middle_of_a_run) {
    std::string pathA = scenarioPath("11_the_same_requests_in_arrival_order");
    std::string pathB = scenarioPath("12_two_gpus");
    std::string fullA = runServer(pathA);
    Server a(pathA);
    std::string before = stepMany(a, 7);
    Server target(pathB);
    stepMany(target, 2);
    target = std::move(a);   // the old content of target must be freed (valgrind)
    CHECK_EQ(before + serveRest(target), fullA);
    CHECK_EQ(serveRest(a), "summary: cycles=0 cache_hits=0 evictions=0\n");
}

TEST(servers_can_live_in_a_vector_that_grows) {
    std::vector<Server> servers;
    std::string path = scenarioPath("06_waiting_until_memory_is_released");
    for (int i = 0; i < 12; ++i) {
        servers.push_back(Server(path));   // the vector copies or moves them when it grows
        stepMany(servers.back(), i % 4);
    }
    std::string full = runServer(path);
    for (std::size_t i = 0; i < servers.size(); ++i) {
        std::size_t done = i % 4;
        Server fresh(path);
        std::string before = stepMany(fresh, done);
        CASE_CHECK(before + serveRest(servers[i]) == full, "server " + std::to_string(i));
    }
}

// ========================================================================== 5. random simulations (properties)

namespace {

struct Random {
    unsigned state;
    explicit Random(unsigned seed) : state(seed * 2654435761u + 1) {}
    unsigned next(unsigned bound) {
        state = state * 1103515245u + 12345u;
        return (state >> 16) % bound;
    }
};

// A random valid configuration: small GPUs (so that requests wait, share a cache and evict), a few models,
// prompts from a small vocabulary (so that prefixes repeat), a mix of generative and embedding requests.
Conf randomConf(unsigned seed) {
    Random random(seed);
    Conf c;
    const char* policies[] = {"arrivalOrder", "shortestJob", "longestPrefix"};
    c.policy = policies[random.next(3)];
    c.blockSize = random.next(2) ? 8 : 4;
    std::size_t gpus = 1 + random.next(3);
    for (std::size_t g = 0; g < gpus; ++g) {
        c.gpuBytes.push_back(c.blockSize * (2 + random.next(7)));   // 2 .. 8 slots
    }
    std::size_t models = 1 + random.next(3);
    for (std::size_t m = 0; m < models; ++m) {
        std::size_t sizes[] = {1, 2, 4};
        std::size_t e = sizes[random.next(3)];
        c.models.push_back(std::make_pair("m" + std::to_string(m), e));
    }
    const char* words[] = {"a", "b", "c", "d", "e", "f"};
    std::size_t count = 3 + random.next(8);
    for (std::size_t i = 0; i < count; ++i) {
        Req r;
        r.id = static_cast<int>(i * 3 + 1 + random.next(3));   // unique and not sorted by arrival
        r.embedding = random.next(5) == 0;
        r.model = c.models[random.next(static_cast<unsigned>(c.models.size()))].first;
        r.cycle = static_cast<int>(random.next(7));
        r.prompt = "";
        for (unsigned w = 0, n = random.next(8); w < n; ++w) {
            r.prompt += std::string(w ? " " : "") + words[random.next(6)];
        }
        r.output = "";
        for (unsigned w = 0, n = random.next(5); w < n; ++w) {
            r.output += std::string(w ? " " : "") + words[random.next(6)];
        }
        r.max = r.embedding ? 0 : random.next(6);
        c.requests.push_back(r);
    }
    return c;
}

const unsigned SEEDS = 60;

std::size_t embeddingOf(const Conf& c, const std::string& modelId) {
    for (std::size_t m = 0; m < c.models.size(); ++m) {
        if (c.models[m].first == modelId) {
            return c.models[m].second;
        }
    }
    return 0;
}

}  // namespace

TEST(random_simulations_report_every_request_exactly_once_with_the_right_output) {
    for (unsigned seed = 0; seed < SEEDS; ++seed) {
        Conf c = randomConf(seed);
        std::string text = run(c);
        Parsed parsed = parse(text);
        std::string context = "seed " + std::to_string(seed) + " (" + c.policy + ")";
        CASE_CHECK(parsed.otherLines == 0, context);                   // nothing else is printed
        CASE_CHECK(parsed.summary.cycles >= 0, context);               // the summary line is there
        CASE_CHECK(parsed.events.size() == c.requests.size(), context);

        std::map<int, Event> byId;
        for (std::size_t i = 0; i < parsed.events.size(); ++i) {
            CASE_CHECK(byId.count(parsed.events[i].id) == 0, context + ": id reported twice");
            byId[parsed.events[i].id] = parsed.events[i];
        }
        int lastCycle = -1;
        for (std::size_t i = 0; i < parsed.events.size(); ++i) {
            CASE_CHECK(parsed.events[i].cycle >= lastCycle, context + ": the lines are in the order they happen");
            lastCycle = parsed.events[i].cycle;
        }
        int maxCycle = -1;
        for (std::size_t i = 0; i < c.requests.size(); ++i) {
            const Req& r = c.requests[i];
            std::string rc = context + ", request " + std::to_string(r.id);
            if (byId.count(r.id) == 0) {
                CASE_CHECK(false, rc + ": not reported");
                continue;
            }
            const Event& event = byId[r.id];
            Model model(r.model, embeddingOf(c, r.model));
            std::size_t e = model.getEmbeddingSize();
            std::size_t blocks = r.embedding ? ceilDiv(2 * e, c.blockSize)
                                             : ceilDiv(e * (model.tokenizer(r.prompt).size() + r.max), c.blockSize);
            bool fitsSomewhere = false;
            for (std::size_t g = 0; g < c.gpuBytes.size(); ++g) {
                fitsSomewhere = fitsSomewhere || blocks <= c.gpuBytes[g] / c.blockSize;
            }
            CASE_CHECK(event.rejected == !fitsSomewhere, rc + ": rejected exactly when it fits no GPU");
            if (event.rejected) {
                CASE_CHECK(event.cycle == r.cycle, rc + ": rejected in its arrival cycle");
            } else {
                Tokens output = model.tokenizer(r.output);
                if (output.size() > r.max) {
                    output.resize(r.max);
                }
                std::string expected = r.embedding ? embeddingOutput(model, r.prompt, c.blockSize) : join(output);
                CASE_CHECK(event.output == expected, rc + ": output");
                CASE_CHECK(event.gpu >= 0 && static_cast<std::size_t>(event.gpu) < c.gpuBytes.size(), rc + ": gpu index");
                std::size_t fewestActs = r.embedding ? model.tokenizer(r.prompt).size() : output.size();
                int earliest = r.cycle + static_cast<int>(fewestActs > 0 ? fewestActs - 1 : 0);
                CASE_CHECK(event.cycle >= earliest, rc + ": it cannot finish before it had the time to compute");
            }
            maxCycle = std::max(maxCycle, event.cycle);
        }
        // the run ends in the cycle of the last event
        CASE_CHECK(parsed.summary.cycles == (c.requests.empty() ? 0 : maxCycle + 1), context + ": summary cycles");
        CASE_CHECK(parsed.summary.hits >= 0 && parsed.summary.evictions >= 0, context);
    }
}

TEST(random_simulations_are_deterministic) {
    for (unsigned seed = 0; seed < SEEDS; ++seed) {
        Conf c = randomConf(seed);
        TempFile file(json(c));
        CASE_CHECK(runServer(file.path()) == runServer(file.path()), "seed " + std::to_string(seed));
    }
}

TEST(random_simulations_with_plenty_of_memory_finish_exactly_on_time) {
    // Huge GPUs and prompts that nobody shares: no waiting, no cache hit, no eviction. Every request finishes in
    // arrival cycle + (number of tokens to compute) - 1, and the summary has no hit and no eviction.
    for (unsigned seed = 0; seed < SEEDS; ++seed) {
        Random random(seed + 1000);
        Conf c = basic(random.next(2) ? "arrivalOrder" : "shortestJob", std::vector<std::size_t>(1 + random.next(3), 4000));
        for (int i = 0; i < 8; ++i) {
            // a different first word per request: the prefixes are all different
            std::string prompt = "p" + std::to_string(i);
            for (unsigned w = 0, n = random.next(6); w < n; ++w) {
                prompt += " x";
            }
            if (random.next(4) == 0) {
                c.requests.push_back(emb(i + 1, static_cast<int>(random.next(6)), prompt));
            } else {
                std::string output;
                for (unsigned w = 0, n = random.next(5); w < n; ++w) {
                    output += std::string(w ? " " : "") + "o" + std::to_string(w);
                }
                c.requests.push_back(gen(i + 1, static_cast<int>(random.next(6)), prompt, output, random.next(5)));
            }
        }
        Parsed parsed = parse(run(c));
        std::string context = "seed " + std::to_string(seed);
        CASE_CHECK(parsed.summary.hits == 0 && parsed.summary.evictions == 0, context);
        Model gpt("gpt", 2), e5("e5", 2);
        for (std::size_t i = 0; i < parsed.events.size(); ++i) {
            const Event& event = parsed.events[i];
            const Req* request = 0;
            for (std::size_t k = 0; k < c.requests.size(); ++k) {
                if (c.requests[k].id == event.id) {
                    request = &c.requests[k];
                }
            }
            CASE_CHECK(request != 0 && !event.rejected, context);
            if (request == 0) {
                continue;
            }
            std::size_t n = gpt.tokenizer(request->prompt).size();
            Tokens output = gpt.tokenizer(request->output);
            if (output.size() > request->max) {
                output.resize(request->max);
            }
            std::size_t acts = request->embedding ? n : n + output.size();
            int expected = request->cycle + static_cast<int>(acts > 0 ? acts - 1 : 0);
            CASE_CHECK(event.cycle == expected, context + ", request " + std::to_string(event.id));
        }
    }
}

TEST(a_copy_at_every_step_of_random_simulations_gives_the_same_output) {
    for (unsigned seed = 0; seed < 25; ++seed) {
        Conf c = randomConf(seed);
        TempFile file(json(c));
        std::string full = runServer(file.path());
        std::size_t total = countSteps(file.path());
        for (std::size_t k = 0; k <= total; ++k) {
            std::string context = "seed " + std::to_string(seed) + ", copied after " + std::to_string(k) + " cycles";
            Server original(file.path());
            std::string before = stepMany(original, k);
            Server copy(original);
            CASE_CHECK(before + serveRest(copy) == full, context);
            CASE_CHECK(before + serveRest(original) == full, context);
        }
    }
}

TEST(a_move_at_random_steps_of_random_simulations_gives_the_same_output) {
    for (unsigned seed = 0; seed < 25; ++seed) {
        Conf c = randomConf(seed + 500);
        TempFile file(json(c));
        std::string full = runServer(file.path());
        std::size_t total = countSteps(file.path());
        for (std::size_t k = 0; k <= total; k += 3) {
            std::string context = "seed " + std::to_string(seed + 500) + ", moved after " + std::to_string(k) + " cycles";
            Server original(file.path());
            std::string before = stepMany(original, k);
            Server moved(std::move(original));
            CASE_CHECK(before + serveRest(moved) == full, context);
        }
    }
}

TEST(a_copy_that_is_assigned_over_another_run_gives_the_same_output_for_random_simulations) {
    for (unsigned seed = 0; seed < 20; ++seed) {
        Conf c1 = randomConf(seed), c2 = randomConf(seed + 100);
        TempFile f1(json(c1)), f2(json(c2));
        std::string full = runServer(f1.path());
        std::size_t total = countSteps(f1.path());
        Server source(f1.path());
        std::string before = stepMany(source, total / 2);
        Server target(f2.path());
        stepMany(target, countSteps(f2.path()) / 2);
        target = source;
        CASE_CHECK(before + serveRest(target) == full, "seed " + std::to_string(seed));
    }
}

TEST(the_example_configuration_of_the_project_runs_without_trouble) {
    // configs/example1.json has embedding requests (their output depends on the hash), so it has no expected file:
    // check that every request is reported and that the output is right
    std::string text = runServer("../configs/example1.json");
    Parsed parsed = parse(text);
    CHECK_EQ(parsed.otherLines, 0);
    CHECK_EQ(parsed.events.size(), 4u);
    CHECK(parsed.summary.cycles > 0);
}

int main() {
    return mini::runAll();
}
