#include "rag/state_graph.hpp"
#include "rag/hash_utils.hpp"

#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <optional>
#include <sstream>
#include <tuple>
#include <unordered_map>
#include <unordered_set>

namespace rag {

using json = nlohmann::json;

namespace {

std::string trim_copy(const std::string& s) {
    const auto first = s.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) return "";
    const auto last = s.find_last_not_of(" \t\r\n");
    return s.substr(first, last - first + 1);
}

std::string to_lower_copy(const std::string& s) {
    std::string out = s;
    for (char& ch : out) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return out;
}

std::string strip_markdown_json_fence(std::string s) {
    s = trim_copy(s);
    if (s.rfind("```", 0) == 0) {
        const auto nl = s.find('\n');
        if (nl != std::string::npos) s = s.substr(nl + 1);
        const auto close = s.rfind("```");
        if (close != std::string::npos) s = s.substr(0, close);
    }
    return trim_copy(s);
}

std::string truncate_utf8_bytes(const std::string& input, size_t max_bytes) {
    if (input.size() <= max_bytes) return input;
    size_t end = max_bytes;
    while (end > 0 && (static_cast<unsigned char>(input[end]) & 0xC0) == 0x80) {
        --end;
    }
    return input.substr(0, end);
}

bool is_clear_exact_query(const std::string& query) {
    if (query.find(',') != std::string::npos || query.find('?') != std::string::npos) {
        return false;
    }

    static const std::unordered_set<std::string> kVagueOrCompoundMarkers = {
        "about", "and", "build", "details", "explain", "help", "how",
        "implement", "info", "it", "overview", "stuff", "summarize",
        "summary", "that", "these", "they", "them", "things", "this",
        "those", "vs", "what", "when", "where", "which", "who", "why"
    };

    std::vector<std::string> words;
    std::istringstream iss(query);
    std::string word;
    while (iss >> word) {
        words.push_back(std::move(word));
    }
    if (words.empty() || words.size() >= 5) return false;

    std::string tok;
    auto check_tok = [&]() -> bool {
        if (!tok.empty() && kVagueOrCompoundMarkers.count(tok) > 0) return true;
        tok.clear();
        return false;
    };
    for (char ch : query) {
        if (std::isalnum(static_cast<unsigned char>(ch))) {
            tok.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
        } else if (check_tok()) {
            return false;
        }
    }
    if (check_tok()) return false;

    if (words.size() == 1) {
        const std::string& w = words[0];
        bool has_upper = false;
        bool has_symbol_or_digit = false;
        for (unsigned char c : w) {
            if (std::isupper(c)) has_upper = true;
            if (std::isdigit(c) || c == '_' || c == ':' || c == '-' || c == '.') {
                has_symbol_or_digit = true;
            }
        }
        return has_upper || has_symbol_or_digit;
    }

    return true;
}

std::optional<std::pair<std::string, std::vector<std::string>>> parse_query_rewrite_json(
    const std::string& raw_text,
    const std::string& fallback_query,
    bool allow_multi) {
    try {
        const auto j = json::parse(strip_markdown_json_fence(raw_text));
        if (!j.is_object()) return std::nullopt;

        std::string standalone;
        if (j.contains("standalone_query") && j["standalone_query"].is_string()) {
            standalone = trim_copy(j["standalone_query"].get<std::string>());
        }

        std::vector<std::string> sub_queries;
        std::unordered_set<std::string> seen;
        if (j.contains("sub_queries") && j["sub_queries"].is_array()) {
            for (const auto& item : j["sub_queries"]) {
                if (!item.is_string()) continue;
                std::string sq = trim_copy(item.get<std::string>());
                if (sq.empty()) continue;
                const std::string low = to_lower_copy(sq);
                if (seen.insert(low).second) {
                    sub_queries.push_back(std::move(sq));
                    if (sub_queries.size() >= 3) break;
                }
            }
        }

        if (standalone.empty() && sub_queries.empty()) return std::nullopt;

        const std::string effective_standalone = !standalone.empty() ? standalone : fallback_query;
        std::vector<std::string> final_queries;
        if (!allow_multi || sub_queries.empty()) {
            final_queries.push_back(effective_standalone);
        } else {
            final_queries = std::move(sub_queries);
        }
        return std::make_pair(effective_standalone, std::move(final_queries));
    } catch (...) {
        return std::nullopt;
    }
}

float lexical_overlap_score(const std::string& query, const std::string& content) {
    static const std::unordered_set<std::string> kStopwords = {
        "about", "and", "are", "can", "could", "did", "does", "for", "from",
        "had", "has", "have", "how", "into", "should", "that", "the", "their",
        "them", "there", "these", "they", "this", "those", "use", "used",
        "using", "was", "were", "what", "when", "where", "which", "who",
        "whom", "why", "will", "with", "would", "you", "your"
    };

    const std::string q_low = to_lower_copy(query);
    const std::string c_low = to_lower_copy(content);
    std::unordered_set<std::string> all_terms;
    std::unordered_set<std::string> filtered_terms;
    std::string cur;
    auto flush_term = [&]() {
        if (cur.size() >= 3) {
            all_terms.insert(cur);
            if (kStopwords.count(cur) == 0) {
                filtered_terms.insert(cur);
            }
        }
        cur.clear();
    };
    for (char ch : q_low) {
        if (std::isalnum(static_cast<unsigned char>(ch)) || ch == '_') {
            cur.push_back(ch);
        } else {
            flush_term();
        }
    }
    flush_term();

    const auto& terms = !filtered_terms.empty() ? filtered_terms : all_terms;
    if (terms.empty()) return 0.0f;

    size_t matched = 0;
    for (const auto& t : terms) {
        if (c_low.find(t) != std::string::npos) ++matched;
    }
    return static_cast<float>(matched) / static_cast<float>(terms.size());
}

void recompute_source_scores(GraphState& state) {
    state.top_score = 0.0;
    state.mean_score = 0.0;
    if (state.sources.empty()) return;
    double sum = 0.0;
    for (const auto& s : state.sources) {
        if (s.score > state.top_score) state.top_score = s.score;
        sum += s.score;
    }
    state.mean_score = sum / static_cast<double>(state.sources.size());
}

std::vector<RetrievedSource> select_diverse_sources(const std::vector<RetrievedSource>& ranked,
                                                    int keep_limit,
                                                    int neighbor_window) {
    if (keep_limit <= 0) return {};
    const size_t limit = std::min(static_cast<size_t>(keep_limit), ranked.size());
    if (neighbor_window <= 0 || ranked.size() <= limit) {
        return std::vector<RetrievedSource>(ranked.begin(), ranked.begin() + static_cast<std::ptrdiff_t>(limit));
    }

    std::vector<RetrievedSource> picked;
    picked.reserve(limit);
    std::vector<bool> used(ranked.size(), false);

    // Pass 1: avoid picking candidates within +/- neighbor_window of an already chosen seed in the same document
    for (size_t i = 0; i < ranked.size() && picked.size() < limit; ++i) {
        const auto& cand = ranked[i];
        bool too_close = false;
        for (const auto& s : picked) {
            if (!cand.doc_id.empty() && s.doc_id == cand.doc_id &&
                std::abs(s.chunk_index - cand.chunk_index) <= neighbor_window) {
                too_close = true;
                break;
            }
        }
        if (!too_close) {
            used[i] = true;
            picked.push_back(cand);
        }
    }

    // Pass 2: backfill remaining slots in rank order if fewer than keep_limit non-adjacent candidates exist
    for (size_t i = 0; i < ranked.size() && picked.size() < limit; ++i) {
        if (!used[i]) {
            picked.push_back(ranked[i]);
        }
    }
    return picked;
}

std::vector<RetrievedSource> select_diverse_multi_query_sources(
    const std::vector<std::vector<RetrievedSource>>& per_query_lists,
    const std::vector<RetrievedSource>& global_ranked,
    int keep_limit,
    int neighbor_window) {
    if (per_query_lists.size() <= 1) {
        return select_diverse_sources(global_ranked, keep_limit, neighbor_window);
    }
    if (keep_limit <= 0 || global_ranked.empty()) return {};
    const size_t limit = std::min(static_cast<size_t>(keep_limit), global_ranked.size());

    std::vector<RetrievedSource> picked;
    picked.reserve(limit);
    std::unordered_set<uint64_t> picked_ids;
    picked_ids.reserve(limit);
    std::vector<size_t> cursors(per_query_lists.size(), 0);

    auto is_adjacent_to_picked = [&](const RetrievedSource& cand) -> bool {
        if (neighbor_window <= 0 || cand.doc_id.empty()) return false;
        for (const auto& s : picked) {
            if (s.doc_id == cand.doc_id && std::abs(s.chunk_index - cand.chunk_index) <= neighbor_window) {
                return true;
            }
        }
        return false;
    };

    // Pass 1: round-robin across sub-query rankings while respecting +/- neighbor_window diversity
    while (picked.size() < limit) {
        bool progressed = false;
        for (size_t qi = 0; qi < per_query_lists.size() && picked.size() < limit; ++qi) {
            const auto& lst = per_query_lists[qi];
            while (cursors[qi] < lst.size()) {
                const auto& cand = lst[cursors[qi]++];
                if (picked_ids.count(cand.chunk_id) > 0 || is_adjacent_to_picked(cand)) {
                    continue;
                }
                picked_ids.insert(cand.chunk_id);
                picked.push_back(cand);
                progressed = true;
                break;
            }
        }
        if (!progressed) break;
    }

    // Pass 2: backfill remaining slots from global RRF ranking
    for (const auto& cand : global_ranked) {
        if (picked.size() >= limit) break;
        if (picked_ids.insert(cand.chunk_id).second) {
            picked.push_back(cand);
        }
    }
    return picked;
}

std::string strip_duplicate_section_prefix(const std::string& accumulated_run,
                                           const std::string& next_content) {
    constexpr const char* kPrefix = "[Section: ";
    constexpr size_t kPrefixLen = 10;
    if (next_content.rfind(kPrefix, 0) != 0) return next_content;

    const auto nl_pos = next_content.find('\n');
    const auto close_pos = next_content.find(']');
    if (close_pos == std::string::npos || (nl_pos != std::string::npos && close_pos > nl_pos)) {
        return next_content;
    }

    const std::string tag = next_content.substr(0, close_pos + 1);
    const std::string breadcrumb = next_content.substr(kPrefixLen, close_pos - kPrefixLen);
    const auto sep_pos = breadcrumb.rfind(" > ");
    const std::string leaf = trim_copy(sep_pos != std::string::npos ? breadcrumb.substr(sep_pos + 3) : breadcrumb);

    const bool seen_tag = accumulated_run.find(tag) != std::string::npos;
    const bool seen_heading = !leaf.empty() && accumulated_run.find("# " + leaf) != std::string::npos;
    if (!seen_tag && !seen_heading) {
        return next_content;
    }

    size_t body_start = close_pos + 1;
    while (body_start < next_content.size() &&
           (next_content[body_start] == '\r' || next_content[body_start] == '\n')) {
        ++body_start;
    }
    return next_content.substr(body_start);
}

std::string format_score(float score) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(3) << score;
    return oss.str();
}

} // namespace

StateGraph::StateGraph(std::shared_ptr<ModelRegistry> registry,
                       std::shared_ptr<HnswVectorIndex> index,
                       std::shared_ptr<storage::SqliteStore> store,
                       RagPipelineConfig pipeline_cfg)
    : registry_(std::move(registry)),
      index_(std::move(index)),
      store_(std::move(store)),
      pipeline_cfg_(pipeline_cfg) {}

std::string StateGraph::build_system_prompt() const {
    return "You are an expert Retrieval-Augmented Generation assistant. "
           "Synthesize a thorough, well-structured, directly grounded answer using ONLY the retrieved context passages and conversation history. "
           "Avoid robotic preambles like 'Based on the provided context'.\n"
           "Guidelines:\n"
           "1. Address every part and sub-question of the user's request completely. Organize multi-part answers with clear Markdown headings, bulleted workflows, architectural details, and code snippets or commands whenever present in the context.\n"
           "2. Cite supporting facts inline using the EXACT single-chunk format [filename#chunk_index] (for example, [guide.pdf#4]). Never combine multiple indices in one bracket (write [doc.md#1] [doc.md#2], not [doc.md#1#2] or [doc.md#1, 2]) and never use bare numeric citations like [1].\n"
           "3. Do not invent facts, APIs, or implementation steps that are not supported by the retrieved context. "
           "If the retrieved passages only partially cover the request, answer the supported parts thoroughly first, then add a concise 'Missing from Indexed Knowledge Base' section listing the specific subtopics or runnable details not present in the indexed sources.";
}

std::string StateGraph::build_user_prompt(const std::string& query, const std::vector<RetrievedSource>& sources) const {
    if (sources.empty()) {
        return "Context:\n(none)\n\nQuestion: " + query + "\nAnswer:";
    }

    struct OrderedSource {
        size_t priority_idx = 0;
        std::string group_key;
        RetrievedSource src;
    };
    std::vector<OrderedSource> items;
    items.reserve(sources.size());
    for (size_t i = 0; i < sources.size(); ++i) {
        const std::string key = !sources[i].doc_id.empty() ? sources[i].doc_id : sources[i].filename;
        items.push_back(OrderedSource{i, key, sources[i]});
    }

    std::sort(items.begin(), items.end(), [](const OrderedSource& a, const OrderedSource& b) {
        if (a.group_key != b.group_key) return a.group_key < b.group_key;
        if (a.src.chunk_index != b.src.chunk_index) return a.src.chunk_index < b.src.chunk_index;
        return a.priority_idx < b.priority_idx;
    });

    struct ContiguousRun {
        size_t min_priority = 0;
        float max_score = 0.0f;
        std::string filename;
        std::vector<RetrievedSource> chunks;
    };
    std::vector<ContiguousRun> runs;
    for (auto& item : items) {
        if (!runs.empty()) {
            auto& prev_run = runs.back();
            const auto& prev_chunk = prev_run.chunks.back();
            const std::string prev_key = !prev_chunk.doc_id.empty() ? prev_chunk.doc_id : prev_chunk.filename;
            if (prev_key == item.group_key && item.src.chunk_index == prev_chunk.chunk_index + 1) {
                prev_run.min_priority = std::min(prev_run.min_priority, item.priority_idx);
                prev_run.max_score = std::max(prev_run.max_score, item.src.score);
                prev_run.chunks.push_back(std::move(item.src));
                continue;
            }
        }
        ContiguousRun run;
        run.min_priority = item.priority_idx;
        run.max_score = item.src.score;
        run.filename = item.src.filename;
        run.chunks.push_back(std::move(item.src));
        runs.push_back(std::move(run));
    }

    std::sort(runs.begin(), runs.end(), [](const ContiguousRun& a, const ContiguousRun& b) {
        if (a.min_priority != b.min_priority) return a.min_priority < b.min_priority;
        if (a.filename != b.filename) return a.filename < b.filename;
        return a.chunks.front().chunk_index < b.chunks.front().chunk_index;
    });

    const size_t budget = pipeline_cfg_.context_char_budget > 0 ? pipeline_cfg_.context_char_budget : 24000;
    std::string context_buf;
    for (const auto& run : runs) {
        std::string run_header;
        if (run.chunks.size() == 1) {
            const auto& c = run.chunks[0];
            run_header = "[" + c.filename + "#" + std::to_string(c.chunk_index) + "] (relevance: " + format_score(run.max_score) + ")\n";
        } else {
            run_header = "Passage from " + run.filename + " (chunks #" +
                         std::to_string(run.chunks.front().chunk_index) + "-#" +
                         std::to_string(run.chunks.back().chunk_index) +
                         ", relevance: " + format_score(run.max_score) + "):\n";
        }

        if (!context_buf.empty() && context_buf.size() + run_header.size() + 16 > budget) {
            break;
        }

        std::string run_body;
        if (run.chunks.size() == 1) {
            const std::string& content = run.chunks[0].content;
            if (context_buf.size() + run_header.size() + content.size() + 2 <= budget) {
                run_body = content + "\n";
            } else if (context_buf.empty()) {
                const size_t avail = budget > run_header.size() + 1 ? (budget - run_header.size() - 1) : 0;
                run_body = truncate_utf8_bytes(content, avail) + "\n";
            } else {
                continue;
            }
            context_buf += run_header + run_body + "\n";
            continue;
        }

        std::string assembled_text;
        std::string accumulated_raw;
        for (size_t k = 0; k < run.chunks.size(); ++k) {
            const auto& c = run.chunks[k];
            const std::string chunk_text = (k == 0)
                                               ? c.content
                                               : strip_duplicate_section_prefix(accumulated_raw, c.content);
            const std::string chunk_block =
                (k > 0 ? std::string("\n") : std::string()) +
                "[" + c.filename + "#" + std::to_string(c.chunk_index) + "]\n" +
                chunk_text + "\n";

            if (context_buf.size() + run_header.size() + assembled_text.size() + chunk_block.size() + 1 <= budget) {
                assembled_text += chunk_block;
                accumulated_raw += "\n" + c.content;
            } else if (context_buf.empty() && assembled_text.empty()) {
                const std::string tag_line = "[" + c.filename + "#" + std::to_string(c.chunk_index) + "]\n";
                const size_t used = run_header.size() + tag_line.size() + 2;
                const size_t avail = budget > used ? (budget - used) : 0;
                assembled_text += tag_line + truncate_utf8_bytes(chunk_text, avail) + "\n";
                break;
            } else {
                break;
            }
        }
        if (!assembled_text.empty()) {
            context_buf += run_header + assembled_text + "\n";
        }
    }

    if (context_buf.size() > budget) {
        context_buf = truncate_utf8_bytes(context_buf, budget);
    }

    std::ostringstream oss;
    oss << "Context:\n" << context_buf;
    if (!context_buf.empty() && context_buf.back() != '\n') oss << "\n";
    oss << "\nQuestion: " << query << "\nAnswer:";
    return oss.str();
}

std::vector<ChatTurn> StateGraph::load_history(const std::string& thread_id) const {
    std::vector<ChatTurn> history;
    if (!store_ || thread_id.empty()) return history;
    auto records = store_->get_recent_chat_messages(thread_id, 6);
    history.reserve(records.size());
    for (auto& rec : records) {
        history.push_back(ChatTurn{std::move(rec.role), std::move(rec.content)});
    }
    return history;
}

StateGraph::KbContext StateGraph::load_kb_context(const std::string& kb_id) const {
    KbContext ctx;
    if (!store_) {
        ctx.has_indexed_chunks = (index_ && index_->active_count() > 0);
        return ctx;
    }

    std::ostringstream blk;
    if (!kb_id.empty()) {
        const auto kb_chunks = store_->get_chunk_ids_for_kb(kb_id);
        ctx.has_indexed_chunks = !kb_chunks.empty();
        if (auto kb = store_->get_knowledge_base(kb_id)) {
            ctx.kb_name = kb->name;
            ctx.topic_focus = kb->topic_focus;
            ctx.description = kb->description;
            if (!kb->overview_md.empty()) {
                ctx.overview_excerpt = truncate_utf8_bytes(kb->overview_md, 800);
            }
        }
        auto docs = store_->list_documents(kb_id);
        for (const auto& d : docs) {
            if (!d.filename.empty()) ctx.doc_filenames.push_back(d.filename);
            if (ctx.doc_filenames.size() >= 12) break;
        }

        if (!ctx.kb_name.empty()) blk << "Active Knowledge Base: " << ctx.kb_name << "\n";
        if (!ctx.topic_focus.empty()) blk << "Topic Focus: " << ctx.topic_focus << "\n";
        if (!ctx.description.empty()) blk << "Description: " << truncate_utf8_bytes(ctx.description, 240) << "\n";
        if (!ctx.doc_filenames.empty()) {
            blk << "Indexed Documents: ";
            for (size_t i = 0; i < ctx.doc_filenames.size(); ++i) {
                if (i > 0) blk << ", ";
                blk << ctx.doc_filenames[i];
            }
            blk << "\n";
        }
        if (!ctx.overview_excerpt.empty()) {
            blk << "Knowledge Base Overview:\n" << ctx.overview_excerpt << "\n";
        }
    } else {
        ctx.has_indexed_chunks = (index_ && index_->active_count() > 0) && (store_->count_chunks() > 0);
        auto kbs = store_->list_knowledge_bases();
        std::vector<std::string> kb_summaries;
        for (const auto& kb : kbs) {
            if (kb.doc_count <= 0) continue;
            std::string entry = kb.name;
            if (!kb.topic_focus.empty()) entry += " (" + kb.topic_focus + ")";
            kb_summaries.push_back(std::move(entry));
            if (kb_summaries.size() >= 8) break;
        }
        auto docs = store_->list_documents("");
        for (const auto& d : docs) {
            if (!d.filename.empty()) ctx.doc_filenames.push_back(d.filename);
            if (ctx.doc_filenames.size() >= 12) break;
        }

        if (!kb_summaries.empty()) {
            blk << "Workspace Knowledge Bases: ";
            for (size_t i = 0; i < kb_summaries.size(); ++i) {
                if (i > 0) blk << "; ";
                blk << kb_summaries[i];
            }
            blk << "\n";
        }
        if (!ctx.doc_filenames.empty()) {
            blk << "Indexed Documents: ";
            for (size_t i = 0; i < ctx.doc_filenames.size(); ++i) {
                if (i > 0) blk << ", ";
                blk << ctx.doc_filenames[i];
            }
            blk << "\n";
        }
    }

    ctx.prompt_block = blk.str();
    return ctx;
}

void StateGraph::prepare_search_queries(const std::string& query,
                                        const std::vector<ChatTurn>& history,
                                        const KbContext& kb_ctx,
                                        const std::shared_ptr<IGenerator>& generator,
                                        std::function<void(PreparedQueries)> on_ready) {
    PreparedQueries fallback{query, {query}, false};
    if (!generator) {
        on_ready(std::move(fallback));
        return;
    }

    const bool rewrite_enabled = pipeline_cfg_.enable_multi_query || pipeline_cfg_.enable_kb_aware_rewrite;
    if (history.empty() && (!rewrite_enabled || is_clear_exact_query(query))) {
        on_ready(std::move(fallback));
        return;
    }

    GenerateRequest req;
    req.json_mode = true;
    req.temperature = 0.0;
    req.max_output_tokens = 256;
    req.history = history;
    req.system_prompt =
        "You prepare search queries for a hybrid vector + BM25 RAG retriever. "
        "Return ONLY valid JSON with this exact schema: "
        "{\"standalone_query\": \"...\", \"sub_queries\": [\"...\", \"...\"]}. "
        "Rules:\n"
        "- standalone_query: rewrite unclear, typo-ridden, or follow-up user queries into a clear, self-contained query preserving technical symbols and conversation history. "
        "When the query is vague or short (e.g. 'overview', 'errors', 'architecture'), anchor it using the Knowledge Base context below only if relevant; do not force unrelated KB topics onto clearly out-of-domain queries.\n"
        "- sub_queries: generate 1 to 3 distinct, keyword-rich search queries (fixing typos, expanding shorthand, removing filler stopwords).";

    std::ostringstream up;
    if (pipeline_cfg_.enable_kb_aware_rewrite && !kb_ctx.prompt_block.empty()) {
        up << kb_ctx.prompt_block << "\n";
    }
    up << "User query: " << query;
    req.user_prompt = up.str();

    const bool allow_multi = pipeline_cfg_.enable_multi_query;
    generator->generate(req, [query, allow_multi, on_ready = std::move(on_ready)](GenerateResponse resp) {
        PreparedQueries out{query, {query}, false};
        if (!resp.ok || resp.text.empty()) {
            on_ready(std::move(out));
            return;
        }
        if (auto parsed = parse_query_rewrite_json(resp.text, query, allow_multi)) {
            out.standalone_query = std::move(parsed->first);
            out.search_queries = std::move(parsed->second);
            out.used_llm = true;
        }
        on_ready(std::move(out));
    });
}

void StateGraph::embed_queries_with_cache(
    const std::shared_ptr<IEmbedder>& embedder,
    const std::vector<std::string>& queries,
    std::function<void(bool ok, std::vector<std::vector<float>> vecs, std::string error)> cb) {
    if (queries.empty()) {
        cb(false, {}, "No search queries to embed");
        return;
    }

    const std::string model = embedder->model_id();
    std::vector<std::vector<float>> vecs(queries.size());
    std::vector<size_t> missing_indices;
    std::vector<std::string> missing_texts;
    std::vector<std::string> hashes(queries.size());

    for (size_t i = 0; i < queries.size(); ++i) {
        hashes[i] = sha256_hex(queries[i]);
        if (store_ && !hashes[i].empty()) {
            if (auto cached = store_->get_cached_embedding(hashes[i], model)) {
                vecs[i] = std::move(*cached);
                continue;
            }
        }
        missing_indices.push_back(i);
        missing_texts.push_back(queries[i]);
    }

    if (missing_texts.empty()) {
        cb(true, std::move(vecs), "");
        return;
    }

    if (missing_texts.size() == 1) {
        const size_t idx = missing_indices[0];
        const std::string hash = hashes[idx];
        embedder->embed(missing_texts[0], [store = store_, hash, model, idx, vecs = std::move(vecs), cb = std::move(cb)](
                                              bool ok, std::vector<float> vec, std::string err) mutable {
            if (!ok) {
                cb(false, {}, std::move(err));
                return;
            }
            if (store && !hash.empty() && !vec.empty()) {
                store->put_cached_embedding(hash, model, vec);
            }
            vecs[idx] = std::move(vec);
            cb(true, std::move(vecs), "");
        });
        return;
    }

    embedder->batch_embed(
        missing_texts,
        [store = store_, model, vecs = std::move(vecs),
         missing_indices = std::move(missing_indices), hashes = std::move(hashes),
         cb = std::move(cb)](bool ok, std::vector<std::vector<float>> new_vecs, std::string err) mutable {
            if (!ok || new_vecs.size() != missing_indices.size()) {
                cb(false, {}, ok ? "Batch query embedding count mismatch" : std::move(err));
                return;
            }
            for (size_t j = 0; j < missing_indices.size(); ++j) {
                const size_t idx = missing_indices[j];
                vecs[idx] = std::move(new_vecs[j]);
                if (store && !hashes[idx].empty() && !vecs[idx].empty()) {
                    store->put_cached_embedding(hashes[idx], model, vecs[idx]);
                }
            }
            cb(true, std::move(vecs), "");
        });
}

void StateGraph::populate_retrieval(GraphState& state,
                                    const std::vector<std::vector<float>>& qvecs,
                                    const std::vector<std::string>& search_queries,
                                    const std::string& full_query,
                                    bool apply_diversity) {
    state.steps_executed.push_back("retrieve");
    const auto ret_start = std::chrono::steady_clock::now();
    const int candidate_k = std::max(state.top_k * 8, 40);

    const bool scoped_kb = !state.kb_id.empty() && store_ != nullptr;
    std::vector<std::string> kb_doc_ids;
    std::unordered_set<uint64_t> kb_chunk_ids;
    if (scoped_kb) {
        kb_doc_ids = store_->get_doc_ids_for_kb(state.kb_id);
        kb_chunk_ids = store_->get_chunk_ids_for_kb(state.kb_id);
        if (kb_chunk_ids.empty()) {
            const auto ret_end = std::chrono::steady_clock::now();
            state.retrieval_latency_ms = std::chrono::duration<double, std::milli>(ret_end - ret_start).count();
            store_->insert_checkpoint(state.thread_id, "retrieve",
                                      json({{"hits", 0}, {"top_score", 0.0}, {"kb_id", state.kb_id}}).dump());
            return;
        }
    }

    // Multi-query Reciprocal Rank Fusion (RRF, k=60) combining HNSW dense + FTS5 BM25 sparse
    constexpr double kRrf = 60.0;
    const size_t q_count = std::min(qvecs.size(), search_queries.size());
    std::unordered_map<uint64_t, double> rrf_scores;
    std::vector<std::unordered_map<uint64_t, double>> per_query_rrf(q_count);
    std::unordered_map<uint64_t, float> dense_sim;

    for (size_t qi = 0; qi < q_count; ++qi) {
        auto dense_hits = index_->search(qvecs[qi], candidate_k, scoped_kb ? &kb_chunk_ids : nullptr);
        auto fts_hits = store_
                            ? store_->search_fts(search_queries[qi], candidate_k, scoped_kb ? kb_doc_ids : std::vector<std::string>{})
                            : std::vector<storage::FtsHit>{};

        bool any_positive_dense = false;
        for (const auto& h : dense_hits) {
            if (h.score > 0.05f) {
                any_positive_dense = true;
                break;
            }
        }

        for (size_t i = 0; i < dense_hits.size(); ++i) {
            const uint64_t id = dense_hits[i].chunk_id;
            auto it = dense_sim.find(id);
            if (it == dense_sim.end() || dense_hits[i].score > it->second) {
                dense_sim[id] = dense_hits[i].score;
            }
            if (!any_positive_dense || dense_hits[i].score > 0.05f) {
                const double pts = 1.0 / (kRrf + static_cast<double>(i + 1));
                rrf_scores[id] += pts;
                per_query_rrf[qi][id] += pts;
            }
        }
        for (size_t i = 0; i < fts_hits.size(); ++i) {
            const uint64_t id = fts_hits[i].chunk_id;
            const double pts = 1.0 / (kRrf + static_cast<double>(i + 1));
            rrf_scores[id] += pts;
            per_query_rrf[qi][id] += pts;
        }
    }

    std::vector<uint64_t> all_ids;
    all_ids.reserve(rrf_scores.size());
    for (const auto& [id, _] : rrf_scores) all_ids.push_back(id);

    auto chunks = store_->get_chunks_by_ids(all_ids);
    std::unordered_map<uint64_t, storage::ChunkRecord> chunk_by_id;
    chunk_by_id.reserve(chunks.size());
    for (auto& ch : chunks) {
        chunk_by_id.emplace(ch.id, std::move(ch));
    }

    struct RankedCandidate {
        RetrievedSource source;
        double rrf_score;
    };
    auto build_ranked_list = [&](const std::unordered_map<uint64_t, double>& score_map,
                                 const std::string& lex_query,
                                 double consensus_weight) -> std::vector<RetrievedSource> {
        std::vector<RankedCandidate> list;
        list.reserve(score_map.size());
        for (const auto& [cid, base_rrf] : score_map) {
            auto ch_it = chunk_by_id.find(cid);
            if (ch_it == chunk_by_id.end()) continue;
            const auto& c = ch_it->second;
            auto it_sim = dense_sim.find(c.id);
            const float cos_score = (it_sim != dense_sim.end()) ? it_sim->second : 0.40f;
            const float lex = lexical_overlap_score(lex_query, c.content);
            const double fused = base_rrf + 0.005 * static_cast<double>(lex) + consensus_weight * rrf_scores[c.id];
            list.push_back({RetrievedSource{c.id, c.doc_id, c.filename, c.chunk_index, cos_score, c.content}, fused});
        }
        std::sort(list.begin(), list.end(), [](const RankedCandidate& a, const RankedCandidate& b) {
            if (a.rrf_score != b.rrf_score) return a.rrf_score > b.rrf_score;
            if (a.source.score != b.source.score) return a.source.score > b.source.score;
            return a.source.chunk_id < b.source.chunk_id;
        });
        std::vector<RetrievedSource> out;
        out.reserve(list.size());
        for (auto& item : list) out.push_back(std::move(item.source));
        return out;
    };

    std::vector<RetrievedSource> global_ranked = build_ranked_list(rrf_scores, full_query, 0.0);
    std::vector<std::vector<RetrievedSource>> per_query_lists;
    if (q_count > 1) {
        per_query_lists.reserve(q_count);
        for (size_t qi = 0; qi < q_count; ++qi) {
            per_query_lists.push_back(build_ranked_list(per_query_rrf[qi], search_queries[qi], 0.05));
        }
    }

    if (apply_diversity) {
        state.sources = select_diverse_multi_query_sources(
            per_query_lists, global_ranked, state.top_k, pipeline_cfg_.neighbor_window);
    } else {
        const int rerank_pool = std::max(state.top_k * 5, 30);
        state.sources = select_diverse_multi_query_sources(
            per_query_lists, global_ranked, rerank_pool, 0);
    }

    recompute_source_scores(state);
    const auto ret_end = std::chrono::steady_clock::now();
    state.retrieval_latency_ms = std::chrono::duration<double, std::milli>(ret_end - ret_start).count();
    store_->insert_checkpoint(state.thread_id, "retrieve",
                              json({{"hits", state.sources.size()}, {"top_score", state.top_score}, {"sub_queries", q_count}}).dump());
}

void StateGraph::apply_rerank_async(const std::shared_ptr<GraphState>& state,
                                    const std::string& search_query,
                                    const std::shared_ptr<IReranker>& reranker,
                                    std::function<void(const std::string&, const std::string&)> on_step,
                                    std::function<void()> on_ready) {
    if (!reranker || state->sources.size() <= 1) {
        if (state->top_k > 0 && static_cast<int>(state->sources.size()) > state->top_k) {
            state->sources = select_diverse_sources(state->sources, state->top_k, pipeline_cfg_.neighbor_window);
            recompute_source_scores(*state);
        }
        on_ready();
        return;
    }

    std::vector<RerankCandidate> cands;
    cands.reserve(state->sources.size());
    for (const auto& src : state->sources) {
        cands.push_back(RerankCandidate{src.chunk_id, src.content, src.score, 0.0f});
    }
    if (on_step) {
        on_step("rerank", "Reranking " + std::to_string(cands.size()) + " candidates via " + reranker->model_id());
    }

    reranker->rerank(
        search_query,
        std::move(cands),
        state->top_k,
        [this, state, reranker, on_ready = std::move(on_ready)](
            bool ok, std::vector<RerankCandidate> ranked, std::string err) mutable {
            if (ok && !ranked.empty()) {
                std::unordered_map<uint64_t, RetrievedSource> by_id;
                by_id.reserve(state->sources.size());
                for (auto& src : state->sources) {
                    by_id.emplace(src.chunk_id, std::move(src));
                }
                std::vector<RetrievedSource> reordered;
                reordered.reserve(ranked.size());
                for (const auto& r : ranked) {
                    auto it = by_id.find(r.chunk_id);
                    if (it == by_id.end()) continue;
                    RetrievedSource src = std::move(it->second);
                    src.score = r.rerank_score;
                    reordered.push_back(std::move(src));
                }
                if (!reordered.empty()) {
                    state->sources = std::move(reordered);
                    recompute_source_scores(*state);
                    state->steps_executed.push_back("rerank");
                    store_->insert_checkpoint(
                        state->thread_id,
                        "rerank",
                        json({{"model", reranker->model_id()},
                              {"hits", state->sources.size()},
                              {"top_score", state->top_score}})
                            .dump());
                    on_ready();
                    return;
                }
            } else if (!err.empty()) {
                spdlog::warn("Stage-2 reranker ({}) failed ({}); falling back to Stage-1 RRF scores",
                             reranker->model_id(), err);
            }

            if (state->top_k > 0 && static_cast<int>(state->sources.size()) > state->top_k) {
                state->sources = select_diverse_sources(state->sources, state->top_k, pipeline_cfg_.neighbor_window);
            }
            recompute_source_scores(*state);
            on_ready();
        });
}

void StateGraph::expand_and_pack_sources(GraphState& state) const {
    const int window = pipeline_cfg_.neighbor_window;
    if (window <= 0 || !store_ || state.sources.empty()) return;

    std::vector<std::tuple<std::string, int, int>> ranges;
    ranges.reserve(state.sources.size());
    for (const auto& s : state.sources) {
        if (s.doc_id.empty()) continue;
        ranges.emplace_back(s.doc_id, std::max(0, s.chunk_index - window), s.chunk_index + window);
    }
    if (ranges.empty()) return;

    auto fetched = store_->list_chunks_by_doc_ranges(ranges);
    if (fetched.empty()) return;

    struct DocChunkKey {
        std::string doc_id;
        int chunk_index;
        bool operator==(const DocChunkKey& o) const {
            return chunk_index == o.chunk_index && doc_id == o.doc_id;
        }
    };
    struct DocChunkHash {
        size_t operator()(const DocChunkKey& k) const {
            return std::hash<std::string>{}(k.doc_id) ^ (std::hash<int>{}(k.chunk_index) * 2654435761u);
        }
    };

    std::unordered_map<DocChunkKey, storage::ChunkRecord, DocChunkHash> by_doc_idx;
    by_doc_idx.reserve(fetched.size());
    for (auto& ch : fetched) {
        by_doc_idx.emplace(DocChunkKey{ch.doc_id, ch.chunk_index}, std::move(ch));
    }

    constexpr size_t kChunkHeaderOverhead = 48;
    const size_t budget = pipeline_cfg_.context_char_budget > 0 ? pipeline_cfg_.context_char_budget : 24000;
    size_t used_chars = 0;
    std::unordered_set<uint64_t> seen_ids;
    seen_ids.reserve(fetched.size());

    const size_t seed_count = state.sources.size();
    for (size_t i = 0; i < seed_count; ++i) {
        seen_ids.insert(state.sources[i].chunk_id);
        used_chars += state.sources[i].content.size() + kChunkHeaderOverhead;
    }
    if (used_chars >= budget) return;

    // Admit neighbor chunks in seed-relevance order so top seeds get surrounding context first
    for (size_t i = 0; i < seed_count; ++i) {
        const RetrievedSource seed = state.sources[i];
        if (seed.doc_id.empty()) continue;

        for (int dist = 1; dist <= window; ++dist) {
            const int offsets[2] = {seed.chunk_index - dist, seed.chunk_index + dist};
            for (int target_idx : offsets) {
                if (target_idx < 0) continue;
                auto it = by_doc_idx.find(DocChunkKey{seed.doc_id, target_idx});
                if (it == by_doc_idx.end()) continue;
                const auto& nc = it->second;
                if (seen_ids.count(nc.id) > 0) continue;

                const size_t cost = nc.content.size() + kChunkHeaderOverhead;
                if (used_chars + cost > budget) continue;

                seen_ids.insert(nc.id);
                used_chars += cost;
                state.sources.push_back(RetrievedSource{
                    nc.id,
                    nc.doc_id,
                    nc.filename,
                    nc.chunk_index,
                    seed.score * 0.95f,
                    nc.content
                });
            }
        }
    }
}

void StateGraph::execute_retrieval_pass_async(
    const std::shared_ptr<GraphState>& state,
    const PreparedQueries& pq,
    const std::shared_ptr<IEmbedder>& embedder,
    const std::shared_ptr<IReranker>& reranker,
    std::function<void(const std::string&, const std::string&)> on_step,
    std::function<void(bool embed_ok, const std::string& embed_err)> on_ready) {
    state->standalone_query = pq.standalone_query;
    state->search_queries = pq.search_queries;
    state->sources.clear();
    state->top_score = 0.0;
    state->mean_score = 0.0;

    if (on_step) {
        on_step("retrieve", "Embedding query and searching HNSW + FTS5 index");
    }
    const auto embed_start = std::chrono::steady_clock::now();

    embed_queries_with_cache(
        embedder,
        pq.search_queries,
        [this, state, reranker, pq, embed_start,
         on_step = std::move(on_step), on_ready = std::move(on_ready)](
            bool ok, std::vector<std::vector<float>> qvecs, std::string err) mutable {
            const auto embed_end = std::chrono::steady_clock::now();
            state->embed_latency_ms += std::chrono::duration<double, std::milli>(embed_end - embed_start).count();

            if (!ok) {
                state->error = err;
                state->grade_decision = "fallback";
                on_ready(false, err);
                return;
            }

            populate_retrieval(*state, qvecs, pq.search_queries, pq.standalone_query, !reranker);

            apply_rerank_async(
                state,
                pq.standalone_query,
                reranker,
                on_step,
                [this, state, on_ready = std::move(on_ready)]() mutable {
                    expand_and_pack_sources(*state);
                    on_ready(true, "");
                });
        });
}

void StateGraph::prepare_context_async(
    const std::shared_ptr<GraphState>& state,
    const std::shared_ptr<std::vector<ChatTurn>>& history,
    const KbContext& kb_ctx,
    const std::shared_ptr<IEmbedder>& embedder,
    const std::shared_ptr<IGenerator>& generator,
    const std::shared_ptr<IReranker>& reranker,
    std::function<void(const std::string&, const std::string&)> on_step,
    std::function<void(bool embed_ok, const std::string& embed_err)> on_ready) {
    const bool rewrite_enabled = pipeline_cfg_.enable_multi_query || pipeline_cfg_.enable_kb_aware_rewrite;
    const bool will_prepare = !history->empty() || (rewrite_enabled && !is_clear_exact_query(state->query));
    if (on_step && will_prepare) {
        on_step("prepare_queries",
                !history->empty()
                    ? "Contextualizing and decomposing query using conversation history"
                    : "Clarifying and decomposing query with Knowledge Base context");
    }

    prepare_search_queries(
        state->query,
        *history,
        kb_ctx,
        generator,
        [this, state, embedder, reranker, on_step = std::move(on_step), on_ready = std::move(on_ready)](
            PreparedQueries pq) mutable {
            if (pq.used_llm) {
                state->steps_executed.push_back("prepare_queries");
                if (on_step) {
                    on_step("prepare_queries",
                            "Prepared " + std::to_string(pq.search_queries.size()) +
                                " search query(s): " + pq.standalone_query);
                }
            }
            execute_retrieval_pass_async(state, pq, embedder, reranker, std::move(on_step), std::move(on_ready));
        });
}

void StateGraph::rewrite_on_miss_async(
    const std::shared_ptr<GraphState>& state,
    const KbContext& kb_ctx,
    const std::shared_ptr<IEmbedder>& embedder,
    const std::shared_ptr<IGenerator>& generator,
    const std::shared_ptr<IReranker>& reranker,
    std::function<void(const std::string&, const std::string&)> on_step,
    std::function<void(bool retried, bool embed_ok, const std::string& embed_err)> on_ready) {
    state->retry_attempted = true;
    if (!generator) {
        on_ready(false, true, "");
        return;
    }

    if (on_step) {
        on_step("rewrite_on_miss", "Initial search had low relevance; broadening query with Knowledge Base context");
    }

    GenerateRequest req;
    req.json_mode = true;
    req.temperature = 0.2;
    req.max_output_tokens = 256;
    req.system_prompt =
        "The initial RAG search failed to find sufficiently relevant documents. "
        "Rewrite and broaden the user query using synonyms, typo fixes, plain concepts, and terminology from the Knowledge Base context so retrieval can find relevant passages. "
        "Do NOT force unrelated KB topics onto clearly out-of-domain queries. "
        "Return ONLY valid JSON: {\"standalone_query\": \"...\", \"sub_queries\": [\"...\", \"...\"]}.";

    std::ostringstream up;
    if (!kb_ctx.prompt_block.empty()) {
        up << kb_ctx.prompt_block << "\n";
    }
    up << "Original user query: " << state->query << "\n"
       << "Already tried search queries (do not repeat unchanged): ";
    for (size_t i = 0; i < state->search_queries.size(); ++i) {
        if (i > 0) up << " | ";
        up << state->search_queries[i];
    }
    req.user_prompt = up.str();

    std::unordered_set<std::string> prior;
    prior.insert(to_lower_copy(trim_copy(state->query)));
    for (const auto& q : state->search_queries) {
        prior.insert(to_lower_copy(trim_copy(q)));
    }

    generator->generate(
        req,
        [this, state, embedder, reranker, prior = std::move(prior),
         on_step = std::move(on_step), on_ready = std::move(on_ready)](GenerateResponse resp) mutable {
            if (!resp.ok || resp.text.empty()) {
                on_ready(false, true, "");
                return;
            }
            auto parsed = parse_query_rewrite_json(resp.text, state->query, pipeline_cfg_.enable_multi_query);
            if (!parsed) {
                on_ready(false, true, "");
                return;
            }

            std::vector<std::string> distinct;
            for (auto& sq : parsed->second) {
                const std::string low = to_lower_copy(trim_copy(sq));
                if (!low.empty() && prior.count(low) == 0) {
                    distinct.push_back(std::move(sq));
                }
            }
            if (distinct.empty()) {
                const std::string low_sa = to_lower_copy(trim_copy(parsed->first));
                if (!low_sa.empty() && prior.count(low_sa) == 0) {
                    distinct.push_back(parsed->first);
                }
            }
            if (distinct.empty()) {
                on_ready(false, true, "");
                return;
            }

            PreparedQueries retry_pq{parsed->first, std::move(distinct), true};
            state->steps_executed.push_back("rewrite_on_miss");
            if (store_) {
                store_->insert_checkpoint(
                    state->thread_id, "rewrite_on_miss",
                    json({{"standalone_query", retry_pq.standalone_query},
                          {"queries", retry_pq.search_queries}})
                        .dump());
            }
            if (on_step) {
                on_step("rewrite_on_miss", "Retrying search as: " + retry_pq.standalone_query);
            }

            execute_retrieval_pass_async(
                state,
                retry_pq,
                embedder,
                reranker,
                std::move(on_step),
                [on_ready = std::move(on_ready)](bool embed_ok, const std::string& embed_err) {
                    on_ready(true, embed_ok, embed_err);
                });
        });
}

void StateGraph::generate_fallback_suggestions_async(const std::shared_ptr<GraphState>& state,
                                                     const KbContext& kb_ctx,
                                                     const std::shared_ptr<IGenerator>& generator,
                                                     std::function<void()> on_ready) {
    if (!generator || !state->allow_suggestions || !pipeline_cfg_.enable_clarification_suggestions ||
        !kb_ctx.has_indexed_chunks) {
        on_ready();
        return;
    }

    GenerateRequest req;
    req.json_mode = true;
    req.temperature = 0.2;
    req.max_output_tokens = 256;
    req.system_prompt =
        "The user's query did not match indexed passages with high enough confidence. "
        "Explain briefly why it may be ambiguous or out-of-scope, and suggest 2 to 3 concise, clear rewritten questions "
        "strictly grounded in the Knowledge Base topics and documents provided. "
        "Return ONLY valid JSON: {\"hint\": \"...\", \"suggestions\": [\"...\", \"...\"]}.";

    std::ostringstream up;
    if (!kb_ctx.prompt_block.empty()) {
        up << kb_ctx.prompt_block << "\n";
    }
    up << "User query: " << state->query;
    req.user_prompt = up.str();

    generator->generate(req, [this, state, on_ready = std::move(on_ready)](GenerateResponse resp) {
        if (resp.ok && !resp.text.empty()) {
            try {
                const auto j = json::parse(strip_markdown_json_fence(resp.text));
                if (j.is_object()) {
                    if (j.contains("hint") && j["hint"].is_string()) {
                        state->clarification_hint = trim_copy(j["hint"].get<std::string>());
                    }
                    if (j.contains("suggestions") && j["suggestions"].is_array()) {
                        std::unordered_set<std::string> seen;
                        for (const auto& item : j["suggestions"]) {
                            if (!item.is_string()) continue;
                            std::string s = trim_copy(item.get<std::string>());
                            if (s.empty()) continue;
                            const std::string low = to_lower_copy(s);
                            if (seen.insert(low).second) {
                                state->suggested_queries.push_back(std::move(s));
                                if (state->suggested_queries.size() >= 3) break;
                            }
                        }
                    }
                }
            } catch (...) {
            }
        }
        if (!state->suggested_queries.empty() || !state->clarification_hint.empty()) {
            state->steps_executed.push_back("clarify");
            if (store_) {
                store_->insert_checkpoint(
                    state->thread_id, "clarify",
                    json({{"hint", state->clarification_hint},
                          {"suggestions", state->suggested_queries}})
                        .dump());
            }
        }
        on_ready();
    });
}

void StateGraph::resolve_grade_with_retry_async(
    const std::shared_ptr<GraphState>& state,
    const KbContext& kb_ctx,
    const std::shared_ptr<IEmbedder>& embedder,
    const std::shared_ptr<IGenerator>& generator,
    const std::shared_ptr<IReranker>& reranker,
    std::function<void(const std::string&, const std::string&)> on_step,
    std::function<void(bool pass)> on_graded) {
    auto finalize_fallback = [this, state, kb_ctx, generator, on_step, on_graded]() mutable {
        state->grade_decision = "fallback";
        if (state->allow_suggestions && pipeline_cfg_.enable_clarification_suggestions &&
            kb_ctx.has_indexed_chunks && generator && on_step) {
            on_step("clarify", "Generating suggested query rewrites from Knowledge Base context");
        }
        generate_fallback_suggestions_async(state, kb_ctx, generator, [on_graded = std::move(on_graded)]() {
            on_graded(false);
        });
    };

    state->steps_executed.push_back("grade_context");
    const bool pass = !state->sources.empty() && state->top_score >= state->min_score_threshold;
    state->grade_decision = pass ? "generate" : "fallback";
    if (store_) {
        store_->insert_checkpoint(state->thread_id, "grade_context",
                                  json({{"decision", state->grade_decision},
                                        {"top_score", state->top_score}})
                                      .dump());
    }
    if (on_step) {
        on_step("grade_context", "Decision: " + state->grade_decision);
    }

    if (pass) {
        on_graded(true);
        return;
    }

    const bool can_retry = !state->retry_attempted && state->allow_retry_on_miss &&
                           pipeline_cfg_.enable_retry_on_miss && kb_ctx.has_indexed_chunks && generator != nullptr;
    if (!can_retry) {
        finalize_fallback();
        return;
    }

    rewrite_on_miss_async(
        state,
        kb_ctx,
        embedder,
        generator,
        reranker,
        on_step,
        [this, state, on_step, finalize_fallback = std::move(finalize_fallback),
         on_graded](bool retried, bool embed_ok, const std::string& embed_err) mutable {
            if (!retried) {
                finalize_fallback();
                return;
            }
            if (!embed_ok) {
                state->error = embed_err;
                finalize_fallback();
                return;
            }

            state->steps_executed.push_back("grade_context");
            const bool pass2 = !state->sources.empty() && state->top_score >= state->min_score_threshold;
            state->grade_decision = pass2 ? "generate" : "fallback";
            if (store_) {
                store_->insert_checkpoint(state->thread_id, "grade_context",
                                          json({{"decision", state->grade_decision},
                                                {"top_score", state->top_score},
                                                {"after_retry", true}})
                                              .dump());
            }
            if (on_step) {
                on_step("grade_context", "Decision after retry: " + state->grade_decision);
            }
            if (pass2) {
                on_graded(true);
            } else {
                finalize_fallback();
            }
        });
}

void StateGraph::persist_turn(const GraphState& state) {
    if (!store_ || state.thread_id.empty()) return;
    if (!state.query.empty()) {
        store_->insert_chat_message(state.thread_id, "user", state.query);
    }
    if (!state.answer.empty()) {
        store_->insert_chat_message(state.thread_id, "model", state.answer);
    }
}

void StateGraph::persist_trace(const GraphState& s) {
    if (!store_) return;
    json doc_ids = json::array();
    for (const auto& src : s.sources) {
        doc_ids.push_back(src.doc_id);
    }
    storage::QueryTrace t;
    t.trace_id = s.trace_id;
    t.thread_id = s.thread_id;
    t.query = s.query;
    t.embed_latency_ms = s.embed_latency_ms;
    t.retrieval_latency_ms = s.retrieval_latency_ms;
    t.top_k = s.top_k;
    t.top_score = s.top_score;
    t.mean_score = s.mean_score;
    t.retrieved_doc_ids = doc_ids.dump();
    t.grade_decision = s.grade_decision;
    t.llm_model = s.llm_model;
    t.ttft_ms = s.gen_usage.ttft_ms;
    t.generation_latency_ms = s.gen_usage.total_ms;
    t.prompt_tokens = s.gen_usage.prompt_tokens;
    t.completion_tokens = s.gen_usage.completion_tokens;
    t.total_tokens = s.gen_usage.total_tokens;
    store_->insert_trace(t);
}

void StateGraph::run(GraphState initial_state, std::function<void(GraphState)> on_complete) {
    auto state = std::make_shared<GraphState>(std::move(initial_state));
    auto embedder = registry_->embedder();
    auto generator = registry_->generator();
    auto reranker = registry_->reranker();
    state->llm_model = generator->model_id();

    auto history = std::make_shared<std::vector<ChatTurn>>(load_history(state->thread_id));
    auto kb_ctx = std::make_shared<KbContext>(load_kb_context(state->kb_id));

    prepare_context_async(
        state,
        history,
        *kb_ctx,
        embedder,
        generator,
        reranker,
        nullptr,
        [this, state, kb_ctx, embedder, generator, reranker, history, on_complete = std::move(on_complete)](
            bool embed_ok, const std::string& embed_err) mutable {
            if (!embed_ok) {
                state->answer = "Unable to embed query: " + embed_err;
                on_complete(std::move(*state));
                return;
            }

            resolve_grade_with_retry_async(
                state,
                *kb_ctx,
                embedder,
                generator,
                reranker,
                nullptr,
                [this, state, generator, history, on_complete = std::move(on_complete)](bool pass) mutable {
                    if (!pass) {
                        state->steps_executed.push_back("fallback");
                        std::ostringstream fb;
                        fb << "No sufficiently relevant documents were found in the index (top similarity score: "
                           << std::to_string(state->top_score) << ").";
                        if (!state->clarification_hint.empty()) {
                            fb << "\n\n" << state->clarification_hint;
                        } else {
                            fb << " Upload relevant documents or lower the threshold.";
                        }
                        state->answer = fb.str();
                        persist_turn(*state);
                        persist_trace(*state);
                        on_complete(std::move(*state));
                        return;
                    }

                    state->steps_executed.push_back("generate");
                    GenerateRequest req;
                    req.system_prompt = build_system_prompt();
                    req.history = *history;
                    req.user_prompt = build_user_prompt(state->query, state->sources);
                    req.max_output_tokens = pipeline_cfg_.max_output_tokens;
                    generator->generate(req, [this, state, on_complete = std::move(on_complete)](GenerateResponse resp) mutable {
                        if (!resp.ok) {
                            state->error = resp.error;
                            state->answer = "Generation failed: " + resp.error;
                        } else {
                            state->answer = std::move(resp.text);
                            state->gen_usage = resp.usage;
                            persist_turn(*state);
                        }
                        store_->insert_checkpoint(state->thread_id, "generate",
                                                  json({{"total_tokens", state->gen_usage.total_tokens}}).dump());
                        persist_trace(*state);
                        on_complete(std::move(*state));
                    });
                });
        });
}

void StateGraph::run_stream(GraphState initial_state, StreamCallbacks callbacks) {
    auto state = std::make_shared<GraphState>(std::move(initial_state));
    auto cb = std::make_shared<StreamCallbacks>(std::move(callbacks));
    auto embedder = registry_->embedder();
    auto generator = registry_->generator();
    auto reranker = registry_->reranker();
    state->llm_model = generator->model_id();

    auto history = std::make_shared<std::vector<ChatTurn>>(load_history(state->thread_id));
    auto kb_ctx = std::make_shared<KbContext>(load_kb_context(state->kb_id));
    auto on_step = cb->on_step
                       ? [cb](const std::string& step, const std::string& detail) {
                             cb->on_step(step, detail);
                         }
                       : std::function<void(const std::string&, const std::string&)>{};

    prepare_context_async(
        state,
        history,
        *kb_ctx,
        embedder,
        generator,
        reranker,
        on_step,
        [this, state, cb, kb_ctx, embedder, generator, reranker, history, on_step](
            bool embed_ok, const std::string& embed_err) {
            if (!embed_ok) {
                if (cb->on_error) cb->on_error("Embedding failed: " + embed_err);
                return;
            }

            resolve_grade_with_retry_async(
                state,
                *kb_ctx,
                embedder,
                generator,
                reranker,
                on_step,
                [this, state, cb, generator, history](bool pass) {
                    if (cb->on_sources) cb->on_sources(state->sources);

                    if (!pass) {
                        state->steps_executed.push_back("fallback");
                        if (cb->on_step) cb->on_step("fallback", "Context below similarity threshold");
                        if (cb->on_suggestions &&
                            (!state->suggested_queries.empty() || !state->clarification_hint.empty())) {
                            cb->on_suggestions(state->clarification_hint, state->suggested_queries);
                        }
                        std::ostringstream fb;
                        fb << "No sufficiently relevant documents were found in the index (top similarity score: "
                           << std::to_string(state->top_score) << ").";
                        if (!state->clarification_hint.empty()) {
                            fb << "\n\n" << state->clarification_hint;
                        } else {
                            fb << " Upload relevant documents or rephrase your question.";
                        }
                        const std::string fallback_msg = fb.str();
                        state->answer = fallback_msg;
                        if (cb->on_token) cb->on_token(fallback_msg);
                        persist_turn(*state);
                        persist_trace(*state);
                        if (cb->on_done) cb->on_done(*state);
                        return;
                    }

                    state->steps_executed.push_back("generate");
                    if (cb->on_step) cb->on_step("generate", "Streaming grounded response from " + generator->model_id());

                    GenerateRequest req;
                    req.system_prompt = build_system_prompt();
                    req.history = *history;
                    req.user_prompt = build_user_prompt(state->query, state->sources);
                    req.max_output_tokens = pipeline_cfg_.max_output_tokens;
                    generator->stream_generate(
                        req,
                        [state, cb](const std::string& delta) {
                            state->answer += delta;
                            if (cb->on_token) cb->on_token(delta);
                        },
                        [this, state, cb](bool gen_ok, GenerationUsage usage, std::string gen_err) {
                            if (!gen_ok) {
                                state->error = gen_err;
                                if (cb->on_error) cb->on_error(gen_err);
                                return;
                            }
                            state->gen_usage = usage;
                            store_->insert_checkpoint(state->thread_id, "generate",
                                                      json({{"total_tokens", state->gen_usage.total_tokens}}).dump());
                            persist_turn(*state);
                            persist_trace(*state);
                            if (cb->on_done) cb->on_done(*state);
                        });
                });
        });
}

} // namespace rag
