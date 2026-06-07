//
//  ElasticConfig.cpp
//

#include "ElasticConfig.hpp"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <string>

namespace MNN {
namespace Elastic {

namespace {

constexpr std::size_t kMB = 1024ull * 1024ull;

// True iff env var is set AND parses to a "truthy" value. Treat "1", "true",
// "yes", "on" (case-insensitive) as true; "0", "false", "no", "off" as false.
// Anything else is left to the caller's default.
bool parse_bool(const char* s, bool fallback) {
    if (s == nullptr) return fallback;
    std::string v(s);
    std::transform(v.begin(), v.end(), v.begin(),
                   [](unsigned char c) { return std::tolower(c); });
    if (v == "1" || v == "true" || v == "yes" || v == "on")  return true;
    if (v == "0" || v == "false" || v == "no"  || v == "off") return false;
    return fallback;
}

std::size_t parse_size(const char* s, std::size_t fallback) {
    if (s == nullptr) return fallback;
    char* end = nullptr;
    unsigned long long v = std::strtoull(s, &end, 10);
    if (end == s) return fallback;  // no digits parsed
    return static_cast<std::size_t>(v);
}

int parse_int(const char* s, int fallback) {
    if (s == nullptr) return fallback;
    char* end = nullptr;
    long v = std::strtol(s, &end, 10);
    if (end == s) return fallback;
    return static_cast<int>(v);
}

}  // namespace

std::size_t ElasticConfig::target_bytes(std::size_t token_embd_bytes) const {
    return target_bytes_for_budget(budget_mb, token_embd_bytes);
}

std::size_t ElasticConfig::target_bytes_for_budget(std::size_t budget_mb_override,
                                                   std::size_t token_embd_bytes) const {
    // Saturate at 0 — caller should detect target==0 and refuse to enable
    // elastic (the budget is so small there's no room for any weight).
    std::size_t budget   = budget_mb_override * kMB;
    std::size_t kv       = kv_cache_mb        * kMB;
    std::size_t misc     = misc_overhead_mb   * kMB;
    std::size_t reserved = kv + misc;
    std::size_t base     = (budget > reserved) ? (budget - reserved) : 0;
    if (embed_outside_budget) base += token_embd_bytes;
    return base;
}

ElasticConfig ElasticConfig::from_env() {
    return from_env(ElasticConfig{});
}

ElasticConfig ElasticConfig::from_env(const ElasticConfig& base) {
    ElasticConfig c = base;
    c.enabled              = parse_bool(std::getenv("MNN_ELASTIC_ENABLED"),
                                        c.enabled);
    c.budget_mb            = parse_size(std::getenv("MNN_ELASTIC_BUDGET_MB"),
                                        c.budget_mb);
    c.kv_cache_mb          = parse_size(std::getenv("MNN_ELASTIC_KV_CACHE_MB"),
                                        c.kv_cache_mb);
    c.misc_overhead_mb     = parse_size(std::getenv("MNN_ELASTIC_MISC_MB"),
                                        c.misc_overhead_mb);
    if (const char* s = std::getenv("MNN_ELASTIC_PIN_SUFFIXES")) {
        c.pin_suffixes = std::string(s);
    }
    c.embed_outside_budget = parse_bool(std::getenv("MNN_ELASTIC_EMBED_OUTSIDE_BUDGET"),
                                        c.embed_outside_budget);
    c.pool_enabled         = parse_bool(std::getenv("MNN_ELASTIC_POOL_ENABLED"),
                                        c.pool_enabled);
    c.pool_cap_mb          = parse_size(std::getenv("MNN_ELASTIC_POOL_CAP_MB"),
                                        c.pool_cap_mb);
    c.prefetch_lookahead   = parse_int (std::getenv("MNN_ELASTIC_PREFETCH_LOOKAHEAD"),
                                        c.prefetch_lookahead);
    if (const char* s = std::getenv("MNN_ELASTIC_EVICT_POLICY")) {
        std::string v(s);
        std::transform(v.begin(), v.end(), v.begin(),
                       [](unsigned char ch) { return std::tolower(ch); });
        if (v == "mru" || v == "lru") c.evict_policy = v;
    }
    if (const char* s = std::getenv("MNN_ELASTIC_TRACE_CSV")) {
        c.trace_csv = std::string(s);
    }
    // A non-zero budget (or a trace path) without enabled=true is treated as
    // "user forgot to flip enabled": auto-enable. Convenience for the env-only
    // path. A trace supplies its own budget, so it enables even when budget_mb
    // is 0.
    if (!c.enabled &&
        ((c.budget_mb > 0 && std::getenv("MNN_ELASTIC_BUDGET_MB")) ||
         !c.trace_csv.empty())) {
        c.enabled = true;
    }
    return c;
}

}  // namespace Elastic
}  // namespace MNN
