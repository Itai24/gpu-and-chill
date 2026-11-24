// A tiny test runner (the assignment allows only the C++ standard library,
// so there is no Google Test). Not part of the submission.
//
//   TEST(name) { CHECK(cond); CHECK_EQ(a, b); }
//   int main() { return mini::runAll(); }
//
// A failed CHECK prints file:line and the test continues. A crash (segfault)
// stops the whole run, so the last "[ RUN  ]" line tells you which test did it.
#ifndef MINI_TEST_H_
#define MINI_TEST_H_

#include <iostream>
#include <string>
#include <vector>

namespace mini {

struct TestCase {
    const char* name;
    void (*fn)();
};

inline std::vector<TestCase>& registry() {
    static std::vector<TestCase> tests;
    return tests;
}

inline int& failedChecks() {
    static int count = 0;
    return count;
}

struct Registrar {
    Registrar(const char* name, void (*fn)()) {
        TestCase test = {name, fn};
        registry().push_back(test);
    }
};

template <typename A, typename B>
void checkEq(const A& a, const B& b, const char* exprA, const char* exprB,
             const char* file, int line) {
    if (!(a == b)) {
        ++failedChecks();
        std::cerr << "  " << file << ":" << line << ": CHECK_EQ failed: " << exprA
                  << " == " << exprB << "  (got " << a << " vs " << b << ")\n";
    }
}

inline int runAll() {
    int failedTests = 0;
    std::vector<TestCase>& tests = registry();
    for (std::size_t i = 0; i < tests.size(); ++i) {
        int before = failedChecks();
        std::cout << "[ RUN  ] " << tests[i].name << std::endl;
        tests[i].fn();
        if (failedChecks() == before) {
            std::cout << "[  OK  ] " << tests[i].name << std::endl;
        } else {
            std::cout << "[ FAIL ] " << tests[i].name << std::endl;
            ++failedTests;
        }
    }
    std::cout << "\n" << (tests.size() - failedTests) << "/" << tests.size()
              << " tests passed" << std::endl;
    return failedTests == 0 ? 0 : 1;
}

}  // namespace mini

#define TEST(name)                                              \
    static void name();                                         \
    static mini::Registrar registrar_##name(#name, &name);      \
    static void name()

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            ++mini::failedChecks();                                              \
            std::cerr << "  " << __FILE__ << ":" << __LINE__                     \
                      << ": CHECK failed: " #cond "\n";                          \
        }                                                                        \
    } while (0)

#define CHECK_EQ(a, b) mini::checkEq((a), (b), #a, #b, __FILE__, __LINE__)

// Like CHECK, but it also prints what the case was. Used in loops over many sizes, prompts or random seeds.
#define CASE_CHECK(cond, context)                                                           \
    do {                                                                                    \
        if (!(cond)) {                                                                      \
            ++mini::failedChecks();                                                         \
            std::cerr << "  " << __FILE__ << ":" << __LINE__ << ": " << (context) << ": "   \
                      << #cond << "\n";                                                     \
        }                                                                                   \
    } while (0)

#endif
