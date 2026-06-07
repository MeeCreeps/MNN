//
//  ElasticConfig.hpp
//  MNN — elastic Stage 3 (user-facing config + env override)
//
//  Spec §9. Struct passed in via backend config; env overrides for dev-time
//  iteration on-device. Targets are computed once at init from M_floor +
//  kv_cache + misc + token_embd outside-budget toggle (spec §7).
//

#ifndef MNN_ELASTIC_CONFIG_HPP
#define MNN_ELASTIC_CONFIG_HPP

#include <cstddef>
#include <string>

namespace MNN {
namespace Elastic {

struct ElasticConfig {
    bool        enabled               = false;
    std::size_t budget_mb             = 0;       // M_floor; 0 ⇒ disabled
    std::size_t kv_cache_mb           = 128;
    std::size_t misc_overhead_mb      = 256;
    std::string pin_suffixes          = "norm,k,v,q";
    bool        embed_outside_budget  = true;
    bool        pool_enabled          = true;
    std::size_t pool_cap_mb           = 0;       // 0 ⇒ auto = max unpinned
    int         prefetch_lookahead    = 32;
    // Eviction victim-selection policy: "mru" (default, correct for the cyclic
    // LLM layer scan) or "lru" (kept only for on-device A/B comparison).
    std::string evict_policy          = "mru";
    // Optional path to a time→budget CSV (t_sec|t_ms,budget_mb). When set and
    // parseable, the budget varies with wall-clock elapsed time instead of
    // staying fixed at budget_mb (see source/elastic/MemoryTrace.hpp). Empty
    // ⇒ static budget (default, unchanged behaviour).
    std::string trace_csv             = "";

    // Compute the per-block budget from the static budget_mb. token_embd_bytes
    // is added back when embed_outside_budget=true (spec §7) — the embedding is
    // then physically resident on top of the budget rather than charged
    // against it.
    std::size_t target_bytes(std::size_t token_embd_bytes = 0) const;

    // Same computation but against an explicit budget (MB) rather than the
    // static budget_mb — used when a MemoryTrace supplies a time-varying budget.
    std::size_t target_bytes_for_budget(std::size_t budget_mb_override,
                                        std::size_t token_embd_bytes = 0) const;

    // Layer environment-variable overrides on top of `base`. Recognised vars:
    //   MNN_ELASTIC_ENABLED              0|1|true|false
    //   MNN_ELASTIC_BUDGET_MB            uint
    //   MNN_ELASTIC_KV_CACHE_MB          uint
    //   MNN_ELASTIC_MISC_MB              uint
    //   MNN_ELASTIC_PIN_SUFFIXES         "norm,k,v"  (comma list)
    //   MNN_ELASTIC_EMBED_OUTSIDE_BUDGET 0|1
    //   MNN_ELASTIC_POOL_ENABLED         0|1
    //   MNN_ELASTIC_POOL_CAP_MB          uint
    //   MNN_ELASTIC_PREFETCH_LOOKAHEAD   int
    //   MNN_ELASTIC_EVICT_POLICY         mru|lru
    //   MNN_ELASTIC_TRACE_CSV            path to time→budget CSV
    // Missing env vars leave the corresponding field at its base value.
    // Two overloads: C++11 forbids using ElasticConfig() as a default arg
    // inside the same class (the class definition isn't complete yet).
    static ElasticConfig from_env();
    static ElasticConfig from_env(const ElasticConfig& base);
};

}  // namespace Elastic
}  // namespace MNN

#endif  // MNN_ELASTIC_CONFIG_HPP
