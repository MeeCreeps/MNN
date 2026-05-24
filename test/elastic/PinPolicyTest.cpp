//
//  PinPolicyTest.cpp
//  MNN — elastic Stage 3
//

#include "MNNTestSuite.h"
#include <MNN/MNNDefine.h>

#if defined(MNN_USE_ELASTIC)

#include <string>

#include "elastic/PinPolicy.hpp"

using MNN::Elastic::PinPolicy;


class PinPolicyDefaultsTest : public MNNTestCase {
public:
    bool run(int /*precision*/) override {
        PinPolicy p;  // default suffixes "norm,k,v,q"
        // Default suffix matches.
        MNNTEST_ASSERT(p.matches("blk.5.attn_norm"));
        MNNTEST_ASSERT(p.matches("blk.10.attn_k"));
        MNNTEST_ASSERT(p.matches("blk.10.attn_v"));
        MNNTEST_ASSERT(p.matches("blk.10.attn_q"));
        MNNTEST_ASSERT(p.matches("output_norm"));
        MNNTEST_ASSERT(p.matches("blk.0.ffn_norm"));
        // Should NOT match — ffn weights are the bulk that elastic needs to
        // evict. If these were pinned the whole point dies.
        MNNTEST_ASSERT(!p.matches("blk.5.ffn_gate"));
        MNNTEST_ASSERT(!p.matches("blk.5.ffn_up"));
        MNNTEST_ASSERT(!p.matches("blk.5.ffn_down"));
        MNNTEST_ASSERT(!p.matches("blk.0.attn_output"));
        return true;
    }
};
MNNTestSuiteRegister(PinPolicyDefaultsTest, "elastic/pin_defaults");


class PinPolicyLastSegmentTest : public MNNTestCase {
public:
    bool run(int /*precision*/) override {
        // Suffix match is against the LAST segment only — avoids false
        // positives. "norm" is a configured suffix, but "norm_factor"
        // (last segment "factor") must not match.
        PinPolicy p("norm,k");
        MNNTEST_ASSERT(p.matches("model.layer.norm"));
        MNNTEST_ASSERT(!p.matches("model.layer.norm_factor"));  // last seg = factor
        MNNTEST_ASSERT(!p.matches("norm.weight"));              // last seg = weight
        return true;
    }
};
MNNTestSuiteRegister(PinPolicyLastSegmentTest, "elastic/pin_last_segment");


class PinPolicyCustomSuffixTest : public MNNTestCase {
public:
    bool run(int /*precision*/) override {
        PinPolicy p("gate,up");
        MNNTEST_ASSERT(p.matches("blk.5.ffn_gate"));
        MNNTEST_ASSERT(p.matches("blk.5.ffn_up"));
        MNNTEST_ASSERT(!p.matches("blk.5.attn_norm"));
        return true;
    }
};
MNNTestSuiteRegister(PinPolicyCustomSuffixTest, "elastic/pin_custom_suffix");


class PinPolicyEmptyDisablesTest : public MNNTestCase {
public:
    bool run(int /*precision*/) override {
        // Empty list = match nothing (no pin-by-suffix policy at all).
        PinPolicy p("");
        MNNTEST_ASSERT(!p.matches("attn_norm"));
        MNNTEST_ASSERT(!p.matches("ffn_gate"));
        MNNTEST_ASSERT(p.suffixes().empty());
        return true;
    }
};
MNNTestSuiteRegister(PinPolicyEmptyDisablesTest, "elastic/pin_empty_disables");


class PinPolicyWhitespaceToleratedTest : public MNNTestCase {
public:
    bool run(int /*precision*/) override {
        // Tolerate human-formatted CSV with spaces.
        PinPolicy p(" norm, k , v ,q");
        MNNTEST_ASSERT(p.suffixes().size() == 4);
        MNNTEST_ASSERT(p.matches("attn_k"));
        MNNTEST_ASSERT(p.matches("attn_v"));
        return true;
    }
};
MNNTestSuiteRegister(PinPolicyWhitespaceToleratedTest, "elastic/pin_csv_whitespace");


class PinPolicyTokenEmbdRecognitionTest : public MNNTestCase {
public:
    bool run(int /*precision*/) override {
        // is_token_embd recognises the conventional names across MNN/GGUF/HF.
        MNNTEST_ASSERT(PinPolicy::is_token_embd("token_embd"));
        MNNTEST_ASSERT(PinPolicy::is_token_embd("model.embed_tokens"));
        MNNTEST_ASSERT(PinPolicy::is_token_embd("wte"));
        MNNTEST_ASSERT(!PinPolicy::is_token_embd("blk.0.attn_q"));
        MNNTEST_ASSERT(!PinPolicy::is_token_embd("output"));
        return true;
    }
};
MNNTestSuiteRegister(PinPolicyTokenEmbdRecognitionTest, "elastic/pin_token_embd");

#endif  // MNN_USE_ELASTIC
