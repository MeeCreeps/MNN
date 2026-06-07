//
//  MemoryTraceTest.cpp
//  MNNTests — elastic (optional dynamic budget)
//
//  Pure-logic tests for the time→budget CSV parser + step lookup. Writes a
//  small CSV to a temp file, loads it, and checks budget_mb_for_elapsed_us.
//

#include "MNNTestSuite.h"
#include <MNN/MNNDefine.h>

#if defined(MNN_USE_ELASTIC)

#include <cstdio>
#include <string>

#include "elastic/MemoryTrace.hpp"

using MNN::Elastic::MemoryTrace;

namespace {

// Write `content` to a uniquely-named temp file and return its path. Caller
// removes it. Name varies by `tag` so concurrent cases don't collide.
std::string write_temp(const char* tag, const std::string& content) {
    std::string path = std::string("./mnn_elastic_trace_") + tag + ".csv";
    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (f == nullptr) return std::string();
    std::fwrite(content.data(), 1, content.size(), f);
    std::fclose(f);
    return path;
}

}  // namespace

class TraceEmptyByDefaultTest : public MNNTestCase {
public:
    bool run(int /*precision*/) override {
        MemoryTrace t;
        MNNTEST_ASSERT(t.empty());
        // No trace loaded ⇒ budget is 0 (caller keeps its static budget).
        MNNTEST_ASSERT(t.budget_mb_for_elapsed_us(0) == 0);
        return true;
    }
};
MNNTestSuiteRegister(TraceEmptyByDefaultTest, "elastic/trace_empty_default");


class TraceSecStepLookupTest : public MNNTestCase {
public:
    bool run(int /*precision*/) override {
        // 0s:1200, 0.25s:900, 0.5s:700, 1s:1100. Step (hold) semantics.
        std::string path = write_temp("sec",
            "t_sec,budget_mb\n"
            "0.000,1200\n"
            "0.250,900\n"
            "0.500,700\n"
            "1.000,1100\n");
        MNNTEST_ASSERT(!path.empty());

        MemoryTrace t;
        std::string err;
        bool ok = t.load(path, &err);
        std::remove(path.c_str());
        MNNTEST_ASSERT(ok);
        MNNTEST_ASSERT(!t.empty());

        // Before / at the first point → first budget.
        MNNTEST_ASSERT(t.budget_mb_for_elapsed_us(0)        == 1200);
        // Within [0, 0.25) → 1200 (held).
        MNNTEST_ASSERT(t.budget_mb_for_elapsed_us(100000)   == 1200);
        // At 0.25s → 900.
        MNNTEST_ASSERT(t.budget_mb_for_elapsed_us(250000)   == 900);
        // [0.25, 0.5) → 900.
        MNNTEST_ASSERT(t.budget_mb_for_elapsed_us(499999)   == 900);
        // 0.5s → 700.
        MNNTEST_ASSERT(t.budget_mb_for_elapsed_us(500000)   == 700);
        // Past the last point → last budget held.
        MNNTEST_ASSERT(t.budget_mb_for_elapsed_us(5000000)  == 1100);
        return true;
    }
};
MNNTestSuiteRegister(TraceSecStepLookupTest, "elastic/trace_sec_step");


class TraceMsHeaderTest : public MNNTestCase {
public:
    bool run(int /*precision*/) override {
        // t_ms header: 0ms:512, 100ms:256.
        std::string path = write_temp("ms",
            "t_ms,budget_mb\n"
            "0,512\n"
            "100,256\n");
        MNNTEST_ASSERT(!path.empty());

        MemoryTrace t;
        bool ok = t.load(path, nullptr);
        std::remove(path.c_str());
        MNNTEST_ASSERT(ok);
        MNNTEST_ASSERT(t.budget_mb_for_elapsed_us(0)      == 512);
        MNNTEST_ASSERT(t.budget_mb_for_elapsed_us(99999)  == 512);  // < 100ms
        MNNTEST_ASSERT(t.budget_mb_for_elapsed_us(100000) == 256);  // = 100ms
        return true;
    }
};
MNNTestSuiteRegister(TraceMsHeaderTest, "elastic/trace_ms_header");


class TraceBadHeaderTest : public MNNTestCase {
public:
    bool run(int /*precision*/) override {
        std::string path = write_temp("badhdr",
            "time,bytes\n"
            "0,100\n");
        MemoryTrace t;
        std::string err;
        bool ok = t.load(path, &err);
        std::remove(path.c_str());
        MNNTEST_ASSERT(!ok);
        MNNTEST_ASSERT(t.empty());
        MNNTEST_ASSERT(!err.empty());
        return true;
    }
};
MNNTestSuiteRegister(TraceBadHeaderTest, "elastic/trace_bad_header");


class TraceNonMonotonicTest : public MNNTestCase {
public:
    bool run(int /*precision*/) override {
        std::string path = write_temp("nonmono",
            "t_sec,budget_mb\n"
            "0.0,1000\n"
            "0.5,900\n"
            "0.2,800\n");  // goes backwards → reject
        MemoryTrace t;
        std::string err;
        bool ok = t.load(path, &err);
        std::remove(path.c_str());
        MNNTEST_ASSERT(!ok);
        MNNTEST_ASSERT(!err.empty());
        return true;
    }
};
MNNTestSuiteRegister(TraceNonMonotonicTest, "elastic/trace_non_monotonic");


class TraceMissingFileTest : public MNNTestCase {
public:
    bool run(int /*precision*/) override {
        MemoryTrace t;
        std::string err;
        bool ok = t.load("./definitely_missing_trace_file_xyz.csv", &err);
        MNNTEST_ASSERT(!ok);
        MNNTEST_ASSERT(t.empty());
        return true;
    }
};
MNNTestSuiteRegister(TraceMissingFileTest, "elastic/trace_missing_file");

#endif  // MNN_USE_ELASTIC
