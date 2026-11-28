#include <iostream>
#include "ServerPrinter.h"

void ServerPrinter::printRejected(int requestId, int cycle) {
    std::cout << "rejected " << requestId << " cycle=" << cycle << std::endl;
}

void ServerPrinter::printFinished(int requestId, int cycle, std::size_t gpuIndex, const std::string& output) {
    std::cout << "finished " << requestId << " cycle=" << cycle << " gpu=" << gpuIndex << ": " << output << std::endl;
}

void ServerPrinter::printSummary(int cycles, std::size_t cacheHits, std::size_t evictions) {
    std::cout << "summary: cycles=" << cycles << " cache_hits=" << cacheHits << " evictions=" << evictions << std::endl;
}
