//
//  PinPolicy.cpp
//

#include "PinPolicy.hpp"

#include <algorithm>
#include <cctype>

namespace MNN {
namespace Elastic {

namespace {

std::vector<std::string> split_csv(const std::string& s) {
    std::vector<std::string> out;
    std::size_t start = 0;
    while (start <= s.size()) {
        std::size_t comma = s.find(',', start);
        std::size_t end = (comma == std::string::npos) ? s.size() : comma;
        std::string token = s.substr(start, end - start);
        // Trim whitespace — tolerate "norm, k, v, q" the way humans write it.
        while (!token.empty() && std::isspace(static_cast<unsigned char>(token.front()))) {
            token.erase(token.begin());
        }
        while (!token.empty() && std::isspace(static_cast<unsigned char>(token.back()))) {
            token.pop_back();
        }
        if (!token.empty()) out.push_back(token);
        if (comma == std::string::npos) break;
        start = comma + 1;
    }
    return out;
}

// Extract the last segment after splitting on '/', '.', or '_'. We split on
// underscore too so "attn_k" → "k" matches the spec §6 suffix list directly.
std::string last_segment(const std::string& name) {
    auto is_sep = [](char c) { return c == '/' || c == '.' || c == '_'; };
    auto it = std::find_if(name.rbegin(), name.rend(), is_sep);
    if (it == name.rend()) return name;
    return std::string(it.base(), name.end());
}

}  // namespace

PinPolicy::PinPolicy(const std::string& suffix_list)
    : mSuffixes(split_csv(suffix_list)) {}

bool PinPolicy::matches(const std::string& tensor_name) const {
    if (mSuffixes.empty()) return false;
    const std::string seg = last_segment(tensor_name);
    for (const auto& s : mSuffixes) {
        if (seg == s) return true;
    }
    return false;
}

bool PinPolicy::is_token_embd(const std::string& tensor_name) {
    // Match against the last '.'/'/' segment — NOT splitting on '_', since
    // the conventional names ("token_embd", "embed_tokens") are themselves
    // underscore-joined. Splitting on '_' would shred them.
    auto pos = tensor_name.find_last_of("./");
    std::string seg = (pos == std::string::npos)
        ? tensor_name : tensor_name.substr(pos + 1);
    return seg == "token_embd" || seg == "embed_tokens" ||
           seg == "embeddings" || seg == "wte";
}

}  // namespace Elastic
}  // namespace MNN
