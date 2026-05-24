//
//  PinPolicy.hpp
//  MNN — elastic Stage 3 (pin policy by tensor-name suffix)
//
//  Spec §6: pin small per-token-essential weights so they never evict. Match
//  by tensor-name suffix; suffix list is comma-separated and user-configurable
//  via ElasticConfig.pin_suffixes. Default = "norm,k,v,q".
//
//  Match semantics: case-sensitive "ends with" against the last name segment
//  (parts split on '/', '.', or '_'). Examples with default suffix list:
//    "blk.5.attn_norm"        → norm → pin
//    "blk.10.attn_k"          → k    → pin
//    "blk.10.ffn_gate"        → (no match)
//    "token_embd"             → embed-handling lives outside PinPolicy
//                               (see ElasticConfig.embed_outside_budget)
//

#ifndef MNN_ELASTIC_PIN_POLICY_HPP
#define MNN_ELASTIC_PIN_POLICY_HPP

#include <string>
#include <vector>

namespace MNN {
namespace Elastic {

class PinPolicy {
public:
    // suffix_list = "norm,k,v,q" or "" for no pin-by-suffix.
    explicit PinPolicy(const std::string& suffix_list = "norm,k,v,q");

    // Returns true if tensor_name should be pinned. Compares the last
    // segment of the name (split on '/' '.' '_') against each configured
    // suffix exactly. Suffix matching on the full string is too loose
    // ("norm" would match "norm_factor" and we don't want that); matching
    // only the last segment matches MNN/GGUF naming conventions.
    bool matches(const std::string& tensor_name) const;

    // Specific check for token_embd (handled separately from suffix matching
    // because spec §6/§7 treats it as "outside budget" not "pin policy").
    static bool is_token_embd(const std::string& tensor_name);

    // Exposed for diagnostics.
    const std::vector<std::string>& suffixes() const { return mSuffixes; }

private:
    std::vector<std::string> mSuffixes;
};

}  // namespace Elastic
}  // namespace MNN

#endif  // MNN_ELASTIC_PIN_POLICY_HPP
