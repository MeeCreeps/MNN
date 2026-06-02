//
//  MemoryTrace.cpp
//

#include "MemoryTrace.hpp"

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>

namespace MNN {
namespace Transformer {

static std::string trim(const std::string& value) {
    size_t begin = 0;
    while (begin < value.size() && (value[begin] == ' ' || value[begin] == '\t' || value[begin] == '\r')) {
        begin++;
    }
    size_t end = value.size();
    while (end > begin && (value[end - 1] == ' ' || value[end - 1] == '\t' || value[end - 1] == '\r')) {
        end--;
    }
    return value.substr(begin, end - begin);
}

static std::vector<std::string> splitCsvLine(const std::string& line) {
    std::vector<std::string> fields;
    std::string current;
    std::istringstream input(line);
    while (std::getline(input, current, ',')) {
        fields.emplace_back(trim(current));
    }
    return fields;
}

static bool parseDouble(const std::string& text, double* value) {
    char* end = nullptr;
    errno = 0;
    double parsed = std::strtod(text.c_str(), &end);
    if (errno != 0 || end == text.c_str() || *end != '\0') {
        return false;
    }
    *value = parsed;
    return true;
}

bool MemoryTrace::load(const std::string& path, std::string* error) {
    mPoints.clear();
    mPath = path;

    std::ifstream file(path.c_str());
    if (!file.is_open()) {
        if (error != nullptr) {
            *error = "failed to open trace: " + path + ", " + std::strerror(errno);
        }
        return false;
    }

    std::string line;
    if (!std::getline(file, line)) {
        if (error != nullptr) {
            *error = "empty trace: " + path;
        }
        return false;
    }

    auto header = splitCsvLine(line);
    if (header.size() < 2 || (header[0] != "t_sec" && header[0] != "t_ms") || header[1] != "budget_mb") {
        if (error != nullptr) {
            *error = "trace header must be t_sec,budget_mb or t_ms,budget_mb";
        }
        return false;
    }
    const bool timeInMs = header[0] == "t_ms";

    uint64_t lastTimeUs = 0;
    bool hasLastTime = false;
    int lineNumber = 1;
    while (std::getline(file, line)) {
        lineNumber++;
        if (trim(line).empty()) {
            continue;
        }
        auto fields = splitCsvLine(line);
        if (fields.size() < 2) {
            if (error != nullptr) {
                *error = "invalid trace row at line " + std::to_string(lineNumber);
            }
            return false;
        }
        double timeValue = 0.0;
        double budgetMb = 0.0;
        if (!parseDouble(fields[0], &timeValue) || !parseDouble(fields[1], &budgetMb) || timeValue < 0.0 ||
            budgetMb < 0.0) {
            if (error != nullptr) {
                *error = "invalid trace values at line " + std::to_string(lineNumber);
            }
            return false;
        }
        uint64_t timeUs = static_cast<uint64_t>(timeValue * (timeInMs ? 1000.0 : 1000000.0) + 0.5);
        if (hasLastTime && timeUs < lastTimeUs) {
            if (error != nullptr) {
                *error = "trace timestamps must be monotonically increasing at line " + std::to_string(lineNumber);
            }
            return false;
        }
        hasLastTime = true;
        lastTimeUs = timeUs;
        uint64_t budgetBytes = static_cast<uint64_t>(budgetMb * 1024.0 * 1024.0 + 0.5);
        mPoints.push_back({timeUs, budgetBytes});
    }

    if (mPoints.empty()) {
        if (error != nullptr) {
            *error = "trace has no budget rows: " + path;
        }
        return false;
    }
    return true;
}

uint64_t MemoryTrace::budgetBytesForElapsedUs(uint64_t elapsedUs) const {
    if (mPoints.empty()) {
        return 0;
    }
    auto it = std::upper_bound(mPoints.begin(), mPoints.end(), elapsedUs,
                               [](uint64_t t, const Point& point) { return t < point.tUs; });
    if (it == mPoints.begin()) {
        return mPoints.front().budgetBytes;
    }
    --it;
    return it->budgetBytes;
}

} // namespace Transformer
} // namespace MNN
