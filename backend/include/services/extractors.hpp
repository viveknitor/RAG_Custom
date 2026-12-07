#pragma once

#include "rag/model_interfaces.hpp"

#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace rag::services {

struct ExtractionResult {
    bool ok = false;
    std::string source_type; // "markdown" | "text" | "code" | "csv_table" | "html" | "docx" | "pdf" | "image"
    std::string markdown_text;
    std::string error;
};

using ExtractionCallback = std::function<void(ExtractionResult)>;

/**
 * @brief TableExtractorAgent: converts CSV/HTML tables into Markdown tables and annotates
 *        Markdown tables with column headers so retrieval never loses table context.
 */
class TableExtractorAgent {
public:
    static std::string csv_to_markdown(const std::string& csv_text, const std::string& filename = "");
    static std::string annotate_markdown_tables(const std::string& md_text);
};

/**
 * @brief IngestionCoordinatorAgent: routes any uploaded file (.txt, .md, code, .csv, .html,
 *        .docx, .pdf, .png, .jpg, .webp) to the appropriate extractor or VisionExtractorAgent.
 */
class IngestionCoordinatorAgent {
public:
    explicit IngestionCoordinatorAgent(std::shared_ptr<ModelRegistry> registry);

    void extract(const std::string& filename,
                 const std::string& raw_bytes,
                 ExtractionCallback cb);

    static std::string base64_encode(const std::string& bytes);
    static std::string detect_extension(const std::string& filename);
    static std::string extract_docx_markdown(const std::string& zip_bytes);
    static std::string extract_html_markdown(const std::string& html_bytes);

private:
    std::shared_ptr<ModelRegistry> registry_;
};

} // namespace rag::services
