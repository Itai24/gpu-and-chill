#ifndef SERVER_PRINTER_H_
#define SERVER_PRINTER_H_

#include <cstddef>
#include <string>

// All the lines the server writes to the screen. It has no state, so the functions are static.
class ServerPrinter {
public:
    static void printRejected(int requestId, int cycle);
    static void printFinished(int requestId, int cycle, std::size_t gpuIndex, const std::string& output);
    static void printSummary(int cycles, std::size_t cacheHits, std::size_t evictions);
};

#endif
