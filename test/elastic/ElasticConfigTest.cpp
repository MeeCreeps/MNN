//
//  ElasticConfigTest.cpp
//  MNN — elastic Stage 3
//

#include "MNNTestSuite.h"
#include <MNN/MNNDefine.h>

#if defined(MNN_USE_ELASTIC)

#include <cstdlib>
#include <string>

#include "elastic/ElasticConfig.hpp"

using MNN::Elastic::ElasticConfig;

namespace {

// RAII setenv guard — restores prior value (or unsets) on destruction so
// tests don't pollute each other.
class EnvScope {
public:
    EnvScope(const char* k, const char* v) : mKey(k) {
        if (const char* prev = std::getenv(k)) {
            mHadPrev = true;
            mPrev = prev;
        }
        if (v) {
            setenv(k, v, /*overwrite=*/1);
        } else {
            unsetenv(k);
        }
    }
    ~EnvScope() {
        if (mHadPrev) setenv(mKey, mPrev.c_str(), 1);
        else          unsetenv(mKey);
    }
private:
    const char* mKey;
    bool        mHadPrev = false;
    std::string mPrev;
};

}  // namespace


class ConfigDefaultsTest : public MNNTestCase {
public:
    bool run(int /*precision*/) override {
        ElasticConfig c;
        MNNTEST_ASSERT(!c.enabled);
        MNNTEST_ASSERT(c.budget_mb == 0);
        MNNTEST_ASSERT(c.kv_cache_mb == 128);
        MNNTEST_ASSERT(c.misc_overhead_mb == 256);
        MNNTEST_ASSERT(c.pin_suffixes == "norm,k,v,q");
        MNNTEST_ASSERT(c.embed_outside_budget);
        MNNTEST_ASSERT(c.pool_enabled);
        MNNTEST_ASSERT(c.pool_cap_mb == 0);
        MNNTEST_ASSERT(c.prefetch_lookahead == 32);
        return true;
    }
};
MNNTestSuiteRegister(ConfigDefaultsTest, "elastic/config_defaults");


class ConfigTargetBytesTest : public MNNTestCase {
public:
    bool run(int /*precision*/) override {
        ElasticConfig c;
        c.budget_mb        = 1000;
        c.kv_cache_mb      = 128;
        c.misc_overhead_mb = 256;
        c.embed_outside_budget = false;
        const std::size_t MB = 1024ull * 1024ull;
        // (1000 - 128 - 256) MB.
        MNNTEST_ASSERT(c.target_bytes() == (1000 - 128 - 256) * MB);

        // With embed_outside_budget, embd bytes are added back — physical
        // resident = target + token_embd.
        c.embed_outside_budget = true;
        const std::size_t embd = 400ull * MB;
        MNNTEST_ASSERT(c.target_bytes(embd) == (1000 - 128 - 256) * MB + embd);

        // Saturating to 0 when reserves exceed budget — caller should detect
        // and refuse to enable, not silently allow negative.
        c.budget_mb = 100;  // 100 - 128 - 256 < 0 → 0
        c.embed_outside_budget = false;
        MNNTEST_ASSERT(c.target_bytes() == 0);
        return true;
    }
};
MNNTestSuiteRegister(ConfigTargetBytesTest, "elastic/config_target_bytes");


class ConfigEnvOverrideTest : public MNNTestCase {
public:
    bool run(int /*precision*/) override {
        EnvScope a("MNN_ELASTIC_ENABLED",              "1");
        EnvScope b("MNN_ELASTIC_BUDGET_MB",            "512");
        EnvScope c("MNN_ELASTIC_KV_CACHE_MB",          "64");
        EnvScope d("MNN_ELASTIC_MISC_MB",              "128");
        EnvScope e("MNN_ELASTIC_PIN_SUFFIXES",         "norm, k, v");
        EnvScope f("MNN_ELASTIC_EMBED_OUTSIDE_BUDGET", "false");
        EnvScope g("MNN_ELASTIC_POOL_ENABLED",         "yes");
        EnvScope h("MNN_ELASTIC_POOL_CAP_MB",          "200");
        EnvScope i("MNN_ELASTIC_PREFETCH_LOOKAHEAD",   "16");

        ElasticConfig cfg = ElasticConfig::from_env();
        MNNTEST_ASSERT(cfg.enabled);
        MNNTEST_ASSERT(cfg.budget_mb == 512);
        MNNTEST_ASSERT(cfg.kv_cache_mb == 64);
        MNNTEST_ASSERT(cfg.misc_overhead_mb == 128);
        MNNTEST_ASSERT(cfg.pin_suffixes == "norm, k, v");
        MNNTEST_ASSERT(!cfg.embed_outside_budget);
        MNNTEST_ASSERT(cfg.pool_enabled);
        MNNTEST_ASSERT(cfg.pool_cap_mb == 200);
        MNNTEST_ASSERT(cfg.prefetch_lookahead == 16);
        return true;
    }
};
MNNTestSuiteRegister(ConfigEnvOverrideTest, "elastic/config_env_override");


class ConfigEnvAutoEnableTest : public MNNTestCase {
public:
    bool run(int /*precision*/) override {
        // Convenience: setting BUDGET_MB without explicit ENABLED still flips
        // enabled=true. Common dev shorthand.
        EnvScope a("MNN_ELASTIC_BUDGET_MB", "256");
        EnvScope b("MNN_ELASTIC_ENABLED",   nullptr);  // unset
        ElasticConfig cfg = ElasticConfig::from_env();
        MNNTEST_ASSERT(cfg.enabled);
        MNNTEST_ASSERT(cfg.budget_mb == 256);
        return true;
    }
};
MNNTestSuiteRegister(ConfigEnvAutoEnableTest, "elastic/config_env_auto_enable");


class ConfigEnvPartialOverrideTest : public MNNTestCase {
public:
    bool run(int /*precision*/) override {
        // Only some env vars set — others must keep base values.
        EnvScope a("MNN_ELASTIC_BUDGET_MB", "300");
        // Explicitly unset others to avoid pollution from other tests.
        EnvScope b("MNN_ELASTIC_KV_CACHE_MB", nullptr);
        EnvScope c("MNN_ELASTIC_MISC_MB",     nullptr);
        EnvScope d("MNN_ELASTIC_PIN_SUFFIXES",nullptr);

        ElasticConfig base;
        base.kv_cache_mb = 99;
        base.pin_suffixes = "custom";
        ElasticConfig cfg = ElasticConfig::from_env(base);
        MNNTEST_ASSERT(cfg.budget_mb == 300);     // overridden
        MNNTEST_ASSERT(cfg.kv_cache_mb == 99);    // kept from base
        MNNTEST_ASSERT(cfg.pin_suffixes == "custom");
        return true;
    }
};
MNNTestSuiteRegister(ConfigEnvPartialOverrideTest, "elastic/config_env_partial");

#endif  // MNN_USE_ELASTIC
