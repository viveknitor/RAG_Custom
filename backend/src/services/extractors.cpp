#include "services/extractors.hpp"
#include "eval/web_tools.hpp"
#include "rag/utf8_utils.hpp"

#include <spdlog/spdlog.h>
#include <zlib.h>

#include <algorithm>
#include <cctype>
#include <cstring>
#include <sstream>

namespace rag::services {

namespace {

std::string to_lower_ext(const std::string& s) {
    std::string out = s;
    for (char& c : out) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return out;
}

std::vector<std::string> parse_csv_line(const std::string& line) {
    std::vector<std::string> cols;
    std::string cur;
    bool in_quotes = false;
    for (size_t i = 0; i < line.size(); ++i) {
        const char ch = line[i];
        if (ch == '"') {
            if (in_quotes && i + 1 < line.size() && line[i + 1] == '"') {
                cur.push_back('"');
                ++i;
            } else {
                in_quotes = !in_quotes;
            }
        } else if (ch == ',' && !in_quotes) {
            cols.push_back(cur);
            cur.clear();
        } else if (ch != '\r') {
            cur.push_back(ch);
        }
    }
    cols.push_back(cur);
    return cols;
}

uint16_t read_u16_le(const unsigned char* p) {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

uint32_t read_u32_le(const unsigned char* p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

std::string inflate_raw_deflate(const unsigned char* data, size_t comp_size, size_t uncomp_hint) {
    z_stream zs{};
    if (inflateInit2(&zs, -MAX_WBITS) != Z_OK) return "";
    zs.next_in = const_cast<Bytef*>(reinterpret_cast<const Bytef*>(data));
    zs.avail_in = static_cast<uInt>(comp_size);

    std::string out;
    out.resize(std::max<size_t>(uncomp_hint, 4096));
    size_t total = 0;

    int ret = Z_OK;
    do {
        if (total >= out.size()) out.resize(out.size() * 2);
        zs.next_out = reinterpret_cast<Bytef*>(&out[total]);
        zs.avail_out = static_cast<uInt>(out.size() - total);
        ret = inflate(&zs, 0);
        total = out.size() - zs.avail_out;
    } while (ret == Z_OK);

    inflateEnd(&zs);
    if (ret != Z_STREAM_END) return "";
    out.resize(total);
    return out;
}

std::string replace_tag_with(std::string s, const std::string& needle, const std::string& rep) {
    size_t pos = 0;
    while ((pos = s.find(needle, pos)) != std::string::npos) {
        s.replace(pos, needle.size(), rep);
        pos += rep.size();
    }
    return s;
}

} // namespace

std::string TableExtractorAgent::csv_to_markdown(const std::string& csv_text, const std::string& filename) {
    std::istringstream iss(csv_text);
    std::string line;
    std::vector<std::vector<std::string>> rows;
    while (std::getline(iss, line)) {
        if (line.empty() || line == "\r") continue;
        rows.push_back(parse_csv_line(line));
    }
    if (rows.empty()) return "";

    std::ostringstream out;
    if (!filename.empty()) {
        out << "# Table: " << filename << "\n";
    }
    out << "Columns: ";
    for (size_t i = 0; i < rows[0].size(); ++i) {
        if (i > 0) out << ", ";
        out << rows[0][i];
    }
    out << " (" << (rows.size() > 1 ? rows.size() - 1 : 0) << " rows)\n\n";

    auto write_row = [&](const std::vector<std::string>& r) {
        out << "|";
        for (const auto& cell : r) {
            out << " " << cell << " |";
        }
        out << "\n";
    };

    write_row(rows[0]);
    out << "|";
    for (size_t i = 0; i < rows[0].size(); ++i) out << " --- |";
    out << "\n";
    for (size_t r = 1; r < rows.size(); ++r) {
        write_row(rows[r]);
    }
    return out.str();
}

std::string TableExtractorAgent::annotate_markdown_tables(const std::string& md_text) {
    std::istringstream iss(md_text);
    std::string line;
    std::vector<std::string> lines;
    while (std::getline(iss, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        lines.push_back(std::move(line));
    }

    std::ostringstream out;
    for (size_t i = 0; i < lines.size(); ++i) {
        const bool is_table_start =
            lines[i].find('|') != std::string::npos &&
            i + 1 < lines.size() &&
            lines[i + 1].find('|') != std::string::npos &&
            lines[i + 1].find("---") != std::string::npos;

        if (is_table_start && (i == 0 || lines[i - 1].rfind("[Table:", 0) != 0)) {
            out << "[Table: " << lines[i] << "]\n";
        }
        out << lines[i] << "\n";
    }
    return out.str();
}

std::string IngestionCoordinatorAgent::base64_encode(const std::string& bytes) {
    static constexpr char kAlphabet[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((bytes.size() + 2) / 3) * 4);
    uint32_t val = 0;
    int valb = -6;
    for (unsigned char c : bytes) {
        val = (val << 8) + c;
        valb += 8;
        while (valb >= 0) {
            out.push_back(kAlphabet[(val >> valb) & 0x3F]);
            valb -= 6;
        }
    }
    if (valb > -6) out.push_back(kAlphabet[((val << 8) >> (valb + 8)) & 0x3F]);
    while (out.size() % 4) out.push_back('=');
    return out;
}

std::string IngestionCoordinatorAgent::detect_extension(const std::string& filename) {
    const auto dot = filename.rfind('.');
    if (dot == std::string::npos) return "";
    return to_lower_ext(filename.substr(dot));
}

std::string IngestionCoordinatorAgent::extract_docx_markdown(const std::string& zip_bytes) {
    const unsigned char* buf = reinterpret_cast<const unsigned char*>(zip_bytes.data());
    const size_t n = zip_bytes.size();
    size_t pos = 0;
    std::string xml;

    while (pos + 30 <= n) {
        if (buf[pos] == 0x50 && buf[pos + 1] == 0x4B && buf[pos + 2] == 0x03 && buf[pos + 3] == 0x04) {
            const uint16_t comp_method = read_u16_le(buf + pos + 8);
            const uint32_t comp_size = read_u32_le(buf + pos + 18);
            const uint32_t uncomp_size = read_u32_le(buf + pos + 22);
            const uint16_t name_len = read_u16_le(buf + pos + 26);
            const uint16_t extra_len = read_u16_le(buf + pos + 28);
            const size_t data_start = pos + 30 + name_len + extra_len;

            if (pos + 30 + name_len <= n) {
                std::string entry_name(reinterpret_cast<const char*>(buf + pos + 30), name_len);
                if (entry_name == "word/document.xml" && data_start + comp_size <= n) {
                    if (comp_method == 0) {
                        xml.assign(reinterpret_cast<const char*>(buf + data_start), comp_size);
                    } else if (comp_method == 8) {
                        xml = inflate_raw_deflate(buf + data_start, comp_size, uncomp_size);
                    }
                    break;
                }
            }
            if (comp_size > 0 && data_start + comp_size <= n) {
                pos = data_start + comp_size;
                continue;
            }
        }
        ++pos;
    }

    if (xml.empty()) return "";

    xml = replace_tag_with(xml, "</w:p>", "\n");
    xml = replace_tag_with(xml, "</w:tr>", "\n");
    xml = replace_tag_with(xml, "</w:tc>", " | ");
    return eval::WebFetchClient::html_to_text(xml, 500000);
}

std::string IngestionCoordinatorAgent::extract_html_markdown(const std::string& html_bytes) {
    std::string s = replace_tag_with(html_bytes, "</tr>", "\n");
    s = replace_tag_with(s, "</td>", " | ");
    s = replace_tag_with(s, "</th>", " | ");
    return eval::WebFetchClient::html_to_text(s, 500000);
}

IngestionCoordinatorAgent::IngestionCoordinatorAgent(std::shared_ptr<ModelRegistry> registry)
    : registry_(std::move(registry)) {}

void IngestionCoordinatorAgent::extract(const std::string& filename,
                                        const std::string& raw_bytes,
                                        ExtractionCallback cb) {
    const std::string ext = detect_extension(filename);

    if (ext == ".csv") {
        ExtractionResult res;
        res.ok = true;
        res.source_type = "csv_table";
        res.markdown_text = TableExtractorAgent::csv_to_markdown(raw_bytes, filename);
        cb(std::move(res));
        return;
    }

    if (ext == ".html" || ext == ".htm") {
        ExtractionResult res;
        res.ok = true;
        res.source_type = "html";
        res.markdown_text = TableExtractorAgent::annotate_markdown_tables(extract_html_markdown(raw_bytes));
        cb(std::move(res));
        return;
    }

    if (ext == ".docx") {
        auto text = extract_docx_markdown(raw_bytes);
        if (text.empty()) {
            cb(ExtractionResult{false, "docx", "", "Failed to extract word/document.xml from DOCX"});
            return;
        }
        cb(ExtractionResult{true, "docx", TableExtractorAgent::annotate_markdown_tables(text), ""});
        return;
    }

    // Multimodal VisionExtractorAgent for images and PDFs
    std::string mime;
    std::string src_type;
    if (ext == ".png") { mime = "image/png"; src_type = "image"; }
    else if (ext == ".jpg" || ext == ".jpeg") { mime = "image/jpeg"; src_type = "image"; }
    else if (ext == ".webp") { mime = "image/webp"; src_type = "image"; }
    else if (ext == ".pdf") { mime = "application/pdf"; src_type = "pdf"; }

    if (!mime.empty()) {
        auto gen = registry_->generator();
        GenerateRequest req;
        req.temperature = 0.1;
        req.max_output_tokens = 4096;
        req.system_prompt =
            "You are VisionExtractorAgent. Extract ALL readable text, structured tables (as Markdown tables), "
            "and detailed descriptions of any diagrams, charts, or UI elements from the attached file. "
            "Preserve headings and technical terms accurately.";
        req.user_prompt = "Extract complete searchable Markdown from '" + filename + "':";
        req.images.push_back(ImageAttachment{mime, base64_encode(raw_bytes)});  

        gen->generate(req, [src_type, cb = std::move(cb)](GenerateResponse resp) {
            if (!resp.ok || resp.text.empty()) {
                cb(ExtractionResult{false, src_type, "", "Vision extraction failed: " + resp.error});
                return;
            }
            cb(ExtractionResult{true, src_type, TableExtractorAgent::annotate_markdown_tables(resp.text), ""});
        });
        return;
    }

    // Default: plain text, markdown, or source code
    const std::string clean = rag::sanitize_utf8(raw_bytes);
    std::string st = (ext == ".md") ? "markdown" : (ext == ".txt" || ext.empty() ? "text" : "code");
    std::string processed = (st == "markdown")
                                ? TableExtractorAgent::annotate_markdown_tables(clean)
                                : clean;
    cb(ExtractionResult{true, st, std::move(processed), ""});
}

} // namespace rag::services
