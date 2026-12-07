#pragma once

#include <string>
#include <vector>

namespace rag {

struct TextChunk {
    int chunk_index = 0;
    std::string content;
};

/**
 * @brief Recursive character text splitter with configurable chunk size and overlap.
 */
class TextSplitter {
public:
    TextSplitter(size_t chunk_size = 700, size_t chunk_overlap = 100);

    std::vector<TextChunk> split(const std::string& text) const;

private:
    size_t chunk_size_;
    size_t chunk_overlap_;
};

} // namespace rag
