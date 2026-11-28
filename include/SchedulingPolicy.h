#ifndef SCHEDULING_POLICY_H_
#define SCHEDULING_POLICY_H_

#include <vector>

class Request;
class GPU;

/** Decides the order in which the server examines the waiting requests. */
class SchedulingPolicy {
public:
    /** Virtual, because policies are deleted through SchedulingPolicy pointers. */
    virtual ~SchedulingPolicy() = default;
    /** Returns the indices of eligible in the order to examine them. Changes nothing. */
    virtual std::vector<int> choose(const std::vector<const Request*>& eligible, const std::vector<GPU>& gpus) const = 0;
    /** A new copy of the same concrete type. The caller owns it. */
    virtual SchedulingPolicy* clone() const = 0;
};

/** First come, first served. */
class ArrivalOrderPolicy : public SchedulingPolicy {
public:
    /** Earlier admission cycle first, ties by lower id. */
    virtual std::vector<int> choose(const std::vector<const Request*>& eligible,
                                    const std::vector<GPU>& gpus) const override;
    /** A new copy of this ArrivalOrderPolicy. */
    virtual SchedulingPolicy* clone() const override;
};

/** Small requests first. */
class ShortestJobPolicy : public SchedulingPolicy {
public:
    /** Fewer maximum blocks first, ties by lower id. */
    virtual std::vector<int> choose(const std::vector<const Request*>& eligible,
                                    const std::vector<GPU>& gpus) const override;
    /** A new copy of this ShortestJobPolicy. */
    virtual SchedulingPolicy* clone() const override;
};

/** Requests that reuse the most cache first. */
class LongestPrefixPolicy : public SchedulingPolicy {
public:
    /** Longer cached prefix on any GPU first, ties by lower id. */
    virtual std::vector<int> choose(const std::vector<const Request*>& eligible,
                                    const std::vector<GPU>& gpus) const override;
    /** A new copy of this LongestPrefixPolicy. */
    virtual SchedulingPolicy* clone() const override;
};

#endif
