#pragma once

#include <cstdint>
#include <string>

namespace rag {

/**
 * @brief Replaces any invalid or truncated UTF-8 byte sequences with U+FFFD so
 *        JSON serialization and SQLite storage never fail on non-UTF-8 web/file bytes.
 */
inline std::string sanitize_utf8(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    const size_t n = s.size();
    size_t i = 0;

    auto is_cont = [&](size_t idx) -> bool {
        return idx < n && (static_cast<uint8_t>(s[idx]) & 0xC0) == 0x80;
    };

    while (i < n) {
        const uint8_t b = static_cast<uint8_t>(s[i]);
        if (b <= 0x7F) {
            out.push_back(static_cast<char>(b));
            ++i;
        } else if (b >= 0xC2 && b <= 0xDF && is_cont(i + 1)) {
            out.append(s, i, 2);
            i += 2;
        } else if (b >= 0xE0 && b <= 0xEF && is_cont(i + 1) && is_cont(i + 2)) {
            const uint8_t b1 = static_cast<uint8_t>(s[i + 1]);
            const bool valid = !((b == 0xE0 && b1 < 0xA0) || (b == 0xED && b1 >= 0xA0));
            if (valid) out.append(s, i, 3);
            else out.append("\xEF\xBF\xBD");
            i += 3;
        } else if (b >= 0xF0 && b <= 0xF4 && is_cont(i + 1) && is_cont(i + 2) && is_cont(i + 3)) {
            const uint8_t b1 = static_cast<uint8_t>(s[i + 1]);
            const bool valid = !((b == 0xF0 && b1 < 0x90) || (b == 0xF4 && b1 > 0x8F));
            if (valid) out.append(s, i, 4);
            else out.append("\xEF\xBF\xBD");
            i += 4;
        } else {
            out.append("\xEF\xBF\xBD");
            ++i;
        }
    }
    return out;
}

} // namespace rag
