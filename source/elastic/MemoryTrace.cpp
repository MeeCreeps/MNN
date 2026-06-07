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
namespace Elastic {

namespace {

std::string trim(const std::string& value) {
    std::size_t begin = 0;
    while (begin < value.size() &&
           (value[begin] == ' ' || value[begin] == '\t' || value[begin] == '\r')) {
        ++begin;
    }
    std::size_t end = value.size();
    while (end > begin &&
           (value[end - 1] == ' ' || value[end - 1] == '\t' || value[end - 1] == '\r')) {
        --end;
    }
    return value.substr(begin, end - begin);
}

std::vector<std::string> split_csv_line(const std::string& line) {
    std::vector<std::string> fields;
    std::string current;
    std::istringstream input(line);
    while (std::getline(input, current, ',')) {
        fields.emplace_back(trim(current));
    }
    return fields;
}

bool parse_double(const std::string& text, double* value) {
    char* end = nullptr;
    errno = 0;
    double parsed = std::strtod(text.c_str(), &end);
    if (errno != 0 || end == text.c_str() || *end != '\0') {
        return false;
    }
    *value = parsed;
    return true;
}

}  // namespace

bool MemoryTrace::load(const std::string& path, std::string* error) {
    mPoints.clear();
    mPath = path;

    std::ifstream file(path.c_str());
    if (!file.is_open()) {
        if (error) *error = "failed to open trace: " + path;
        return false;
    }

    std::string line;
    if (!std::getline(file, line)) {
        if (error) *error = "empty trace: " + path;
        return false;
    }

    auto header = split_csv_line(line);
    if (header.size() < 2 ||
        (header[0] != "t_sec" && header[0] != "t_ms") ||
        header[1] != "budget_mb") {
        if (error) *error = "trace header must be t_sec,budget_mb or t_ms,budget_mb";
        return false;
    }
    const bool timeInMs = (header[0] == "t_ms");

    std::uint64_t lastTimeUs = 0;
    bool          hasLastTime = false;
    int           lineNumber = 1;
    while (std::getline(file, line)) {
        ++lineNumber;
        if (trim(line).empty()) continue;

        auto fields = split_csv_line(line);
        if (fields.size() < 2) {
            if (error) *error = "invalid trace row at line " + std::to_string(lineNumber);
            return false;
        }
        double timeValue = 0.0;
        double budgetMb  = 0.0;
        if (!parse_double(fields[0], &timeValue) || !parse_double(fields[1], &budgetMb) ||
            timeValue < 0.0 || budgetMb < 0.0) {
            if (error) *error = "invalid trace values at line " + std::to_string(lineNumber);
            return false;
        }
        std::uint64_t timeUs =
            static_cast<std::uint64_t>(timeValue * (timeInMs ? 1000.0 : 1000000.0) + 0.5);
        if (hasLastTime && timeUs < lastTimeUs) {
            if (error)
                *error = "trace timestamps must be monotonically increasing at line " +
                         std::to_string(lineNumber);
            return false;
        }
        hasLastTime = true;
        lastTimeUs  = timeUs;
        mPoints.push_back({timeUs, static_cast<std::uint64_t>(budgetMb + 0.5)});
    }

    if (mPoints.empty()) {
        if (error) *error = "trace has no budget rows: " + path;
        return false;
    }
    return true;
}

std::uint64_t MemoryTrace::budget_mb_for_elapsed_us(std::uint64_t elapsed_us) const {
    if (mPoints.empty()) return 0;
    auto it = std::upper_bound(
        mPoints.begin(), mPoints.end(), elapsed_us,
        [](std::uint64_t t, const Point& point) { return t < point.t_us; });
    if (it == mPoints.begin()) return mPoints.front().budget_mb;
    --it;
    return it->budget_mb;
}

}  // namespace Elastic
}  // namespace MNN
