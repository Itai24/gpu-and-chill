#include <algorithm>
#include <cstddef>
#include "SchedulingPolicy.h"
#include "GPU.h"
#include "Request.h"
#include "Model.h"

namespace {

// The indices of eligible sorted by score (higher or lower first), ties by lower id. Shared by all three policies.
std::vector<int> sortOrder(const std::vector<const Request*>& eligible, const std::vector<long long>& scores,
                           bool higherFirst) {
    std::vector<int> order;
    for (std::size_t i = 0; i < eligible.size(); i++) {
        order.push_back(static_cast<int>(i));
    }

    std::sort(order.begin(), order.end(), [&eligible, &scores, higherFirst](int a, int b) {
        if (scores[a] != scores[b]) {
            return higherFirst ? (scores[a] > scores[b]) : (scores[a] < scores[b]);
        }
        return eligible[a]->getId() < eligible[b]->getId();
    });

    return order;
}

}  // namespace

std::vector<int> ArrivalOrderPolicy::choose(const std::vector<const Request*>& eligible,
                                            const std::vector<GPU>& gpus) const {
    std::vector<long long> scores;
    for (std::size_t i = 0; i < eligible.size(); i++) {
        scores.push_back(eligible[i]->getAdmissionCycle());
    }

    return sortOrder(eligible, scores, false);
}

SchedulingPolicy* ArrivalOrderPolicy::clone() const {
    return new ArrivalOrderPolicy(*this);
}

std::vector<int> ShortestJobPolicy::choose(const std::vector<const Request*>& eligible,
                                           const std::vector<GPU>& gpus) const {
    std::vector<long long> scores;
    for (std::size_t i = 0; i < eligible.size(); i++) {
        std::size_t mem = eligible[i]->getMaxNeededMemory();
        std::size_t blocks = gpus.empty() ? mem : gpus[0].getBlocksForMemory(mem);
        scores.push_back(static_cast<long long>(blocks));
    }

    return sortOrder(eligible, scores, false);
}

SchedulingPolicy* ShortestJobPolicy::clone() const {
    return new ShortestJobPolicy(*this);
}

std::vector<int> LongestPrefixPolicy::choose(const std::vector<const Request*>& eligible,
                                             const std::vector<GPU>& gpus) const {
    std::vector<long long> scores;
    for (const Request* request : eligible) {
        // getCacheableTokens returns a copy of the prompt, so take it once and not once per GPU.
        std::vector<std::string> promptTokens = request->getCacheableTokens();
        std::size_t maxMatchedTokens = 0;
        for (const GPU& gpu : gpus) {
            PrefixMatch match = gpu.findLongestCachedPrefix(request->getModel().getId(),
                                                            request->getModel().getEmbeddingSize(), promptTokens);
            maxMatchedTokens = std::max(match.matchedTokens, maxMatchedTokens);
        }
        scores.push_back(maxMatchedTokens);
    }

    return sortOrder(eligible, scores, true);
}

SchedulingPolicy* LongestPrefixPolicy::clone() const {
    return new LongestPrefixPolicy(*this);
}
