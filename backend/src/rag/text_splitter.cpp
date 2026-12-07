#include "rag/text_splitter.hpp"

#include <algorithm>
#include <sstream>

namespace rag {

namespace {

bool is_heading_line(const std::string& line, int& level, std::string& title) {
    if (line.empty() || line[0] != '#') return false;
    size_t hashes = 0;
    while (hashes < line.size() && hashes < 4 && line[hashes] == '#') ++hashes;
    if (hashes == 0 || hashes > 3 || hashes >= line.size() || line[hashes] != ' ') return false;
    level = static_cast<int>(hashes);
    title = line.substr(hashes + 1);
    while (!title.empty() && (title.back() == '\r' || title.back() == ' ')) title.pop_back();
    return !title.empty();
}

std::string format_breadcrumb(const std::string& h1, const std::string& h2, const std::string& h3) {
    std::string bc;
    if (!h1.empty()) bc += h1;
    if (!h2.empty()) bc += (bc.empty() ? "" : " > ") + h2;
    if (!h3.empty()) bc += (bc.empty() ? "" : " > ") + h3;
    return bc;
}

std::vector<std::string> split_windowed(const std::string& text, size_t chunk_size, size_t chunk_overlap) {
    std::vector<std::string> parts;
    if (text.empty()) return parts;

    size_t start = 0;
    const size_t n = text.size();
    while (start < n) {
        size_t end = std::min(start + chunk_size, n);
        if (end < n) {
            const size_t min_break = start + (chunk_size * 3) / 4;
            size_t split_pos = std::string::npos;
            for (const char* sep : {"\n\n", "\n", ". ", " "}) {
                auto pos = text.rfind(sep, end);
                if (pos != std::string::npos && pos >= min_break) {
                    split_pos = pos + std::char_traits<char>::length(sep);
                    break;
                }
            }
            if (split_pos != std::string::npos && split_pos > start) end = split_pos;
            while (end > start && end < n && (static_cast<unsigned char>(text[end]) & 0xC0) == 0x80) --end;
        }

        auto piece = text.substr(start, end - start);
        const auto first_non_ws = piece.find_first_not_of(" \t\r\n");
        if (first_non_ws != std::string::npos) {
            const auto last_non_ws = piece.find_last_not_of(" \t\r\n");
            parts.push_back(piece.substr(first_non_ws, last_non_ws - first_non_ws + 1));
        }

        if (end >= n) break;
        size_t next_start = (end > chunk_overlap) ? (end - chunk_overlap) : end;
        while (next_start < end && (static_cast<unsigned char>(text[next_start]) & 0xC0) == 0x80) ++next_start;
        start = (next_start <= start) ? end : next_start;
    }
    return parts;
}

} // namespace

TextSplitter::TextSplitter(size_t chunk_size, size_t chunk_overlap)
    : chunk_size_(std::max<size_t>(50, chunk_size)),
      chunk_overlap_(std::min(chunk_overlap, chunk_size_ / 2)) {}

std::vector<TextChunk> TextSplitter::split(const std::string& text) const {
    std::vector<TextChunk> chunks;
    if (text.empty()) return chunks;

    const bool has_structure = (text.find("\n#") != std::string::npos) ||
                               (text.rfind("# ", 0) == 0) ||
                               (text.find("```") != std::string::npos) ||
                               (text.find("\n|") != std::string::npos);

    if (!has_structure) {
        int idx = 0;
        for (auto& part : split_windowed(text, chunk_size_, chunk_overlap_)) {
            chunks.push_back(TextChunk{idx++, std::move(part)});
        }
        return chunks;
    }

    // Structure-aware Markdown / code / table splitter
    std::istringstream iss(text);
    std::string line;
    std::vector<std::string> lines;
    while (std::getline(iss, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        lines.push_back(std::move(line));
    }

    std::string h1, h2, h3;
    std::string current;
    std::string active_table_header;
    std::string active_table_sep;
    bool in_code_fence = false;
    int idx = 0;

    auto emit_chunk = [&](const std::string& raw) {
        const auto first_non_ws = raw.find_first_not_of(" \t\r\n");
        if (first_non_ws != std::string::npos) {
            const auto last_non_ws = raw.find_last_not_of(" \t\r\n");
            chunks.push_back(TextChunk{idx++, raw.substr(first_non_ws, last_non_ws - first_non_ws + 1)});
        }
    };

    auto start_continuation_prefix = [&](const std::string& breadcrumb) {
        std::string prefix;
        if (!breadcrumb.empty()) {
            prefix = "[Section: " + breadcrumb + "]\n";
        }
        if (!active_table_header.empty() && !active_table_sep.empty()) {
            prefix += active_table_header + "\n" + active_table_sep + "\n";
        }
        return prefix;
    };

    auto flush_chunk = [&](const std::string& next_breadcrumb) {
        emit_chunk(current);
        current = start_continuation_prefix(next_breadcrumb);
    };

    for (size_t i = 0; i < lines.size(); ++i) {
        const std::string& ln = lines[i];

        if (ln.rfind("```", 0) == 0) {
            in_code_fence = !in_code_fence;
        }

        if (!in_code_fence) {
            int lvl = 0;
            std::string title;
            if (is_heading_line(ln, lvl, title)) {
                if (lvl == 1) { h1 = title; h2.clear(); h3.clear(); }
                else if (lvl == 2) { h2 = title; h3.clear(); }
                else { h3 = title; }
                active_table_header.clear();
                active_table_sep.clear();

                if (current.size() > chunk_size_ / 2) {
                    flush_chunk("");
                }
            }

            const bool is_table_row = ln.find('|') != std::string::npos;
            if (is_table_row && active_table_header.empty() && i + 1 < lines.size() &&
                lines[i + 1].find('|') != std::string::npos && lines[i + 1].find("---") != std::string::npos) {
                active_table_header = ln;
                active_table_sep = lines[i + 1];
            } else if (!is_table_row) {
                active_table_header.clear();
                active_table_sep.clear();
            }
        }

        // If a single line itself exceeds chunk_size_ (e.g., dense web prose), split it across windows
        if (!in_code_fence && ln.size() > chunk_size_) {
            const std::string bc = format_breadcrumb(h1, h2, h3);
            std::string combined = current + ln;
            const std::string prefix = start_continuation_prefix(bc);
            const size_t body_window = (prefix.size() + 120 < chunk_size_) ? (chunk_size_ - prefix.size()) : chunk_size_;
            auto sub_parts = split_windowed(combined, body_window, chunk_overlap_);
            for (size_t p = 0; p < sub_parts.size(); ++p) {
                if (p == 0 || sub_parts[p].rfind("[Section:", 0) == 0) {
                    emit_chunk(sub_parts[p]);
                } else {
                    emit_chunk(prefix + sub_parts[p]);
                }
            }
            current.clear();
            continue;
        }

        const size_t projected = current.size() + ln.size() + 1;
        const bool can_break = !in_code_fence || current.size() >= chunk_size_ * 2;
        if (projected > chunk_size_ && !current.empty() && can_break) {
            flush_chunk(format_breadcrumb(h1, h2, h3));
        }

        current += ln + "\n";
    }

    if (!current.empty()) {
        emit_chunk(current);
    }

    return chunks;
}

} // namespace rag
