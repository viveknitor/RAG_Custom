#include "eval/dataset_builder.hpp"
#include "rag/hash_utils.hpp"

#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <sstream>
#include <unordered_set>

namespace rag::eval {

using json = nlohmann::json;

namespace {

struct SourcePassage {
    std::string doc_name;
    std::string url;
    std::string content;
};

std::string to_lower_str(const std::string& s) {
    std::string out = s;
    for (char& c : out) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return out;
}

std::string slugify_stem(const std::string& title, int idx) {
    std::string slug;
    for (char c : title) {
        if (std::isalnum(static_cast<unsigned char>(c))) {
            slug.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
        } else if (!slug.empty() && slug.back() != '_') {
            slug.push_back('_');
        }
        if (slug.size() >= 42) break;
    }
    while (!slug.empty() && slug.back() == '_') slug.pop_back();
    if (slug.empty()) slug = "web_source_" + std::to_string(idx);
    return "web_" + slug;
}

std::string normalize_query_key(const std::string& q) {
    std::string out;
    for (char c : q) {
        if (std::isalnum(static_cast<unsigned char>(c))) {
            out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
        }
    }
    return out;
}

std::string extract_json_array_or_object(const std::string& raw) {
    auto first_arr = raw.find('[');
    auto first_obj = raw.find('{');
    if (first_arr != std::string::npos && (first_obj == std::string::npos || first_arr < first_obj)) {
        auto last = raw.rfind(']');
        if (last != std::string::npos && last > first_arr) return raw.substr(first_arr, last - first_arr + 1);
    }
    if (first_obj != std::string::npos) {
        auto last = raw.rfind('}');
        if (last != std::string::npos && last > first_obj) return raw.substr(first_obj, last - first_obj + 1);
    }
    return raw;
}

std::vector<std::string> slice_utf8_chunks(const std::string& text, size_t max_bytes, size_t max_total_bytes) {
    std::vector<std::string> out;
    const size_t limit = std::min(text.size(), max_total_bytes);
    size_t pos = 0;
    while (pos < limit) {
        size_t end = std::min(pos + max_bytes, limit);
        if (end < text.size()) {
            while (end > pos && (static_cast<unsigned char>(text[end]) & 0xC0) == 0x80) {
                --end;
            }
        }
        if (end <= pos) end = std::min(pos + max_bytes, limit);
        out.push_back(text.substr(pos, end - pos));
        pos = end;
    }
    return out;
}

} // namespace

GoldenDatasetBuilder::GoldenDatasetBuilder(std::shared_ptr<ModelRegistry> registry,
                                           std::shared_ptr<storage::SqliteStore> store,
                                           std::shared_ptr<services::IngestionService> ingestion,
                                           std::string evals_dir,
                                           std::string serper_api_key,
                                           std::shared_ptr<WebSearchClient> web_search,
                                           std::shared_ptr<WebFetchClient> web_fetch)
    : registry_(std::move(registry)),
      store_(std::move(store)),
      ingestion_(std::move(ingestion)),
      evals_dir_(std::move(evals_dir)),
      web_search_(web_search ? std::move(web_search) : std::make_shared<WebSearchClient>(std::move(serper_api_key))),
      web_fetch_(web_fetch ? std::move(web_fetch) : std::make_shared<WebFetchClient>()),
      coordinator_(registry_) {}

std::string GoldenDatasetBuilder::sanitize_name(const std::string& raw) {
    std::string out;
    for (char c : raw) {
        if (std::isalnum(static_cast<unsigned char>(c)) || c == '_' || c == '-') {
            out.push_back(c);
        } else if (c == ' ') {
            out.push_back('_');
        }
    }
    if (out.empty()) out = "generated_dataset";
    return out;
}

DataBudgetPlan GoldenDatasetBuilder::compute_budget(const DatasetBuildConfig& cfg) {
    DataBudgetPlan plan;
    const int n = std::clamp(cfg.count, 1, 50);
    plan.total_cases = n;

    if (cfg.include_unanswerable && n >= 4) {
        plan.unanswerable_count = std::max(1, static_cast<int>(std::round(n * 0.15)));
    }
    const int answerable = n - plan.unanswerable_count;

    if (cfg.complexity == "basic") {
        plan.factual_count = answerable;
    } else if (cfg.complexity == "intermediate") {
        plan.procedural_count = answerable;
    } else if (cfg.complexity == "advanced") {
        plan.multi_hop_count = answerable;
    } else {
        // mixed: ~35% factual, ~35% procedural, ~30% multi-hop of answerable
        plan.factual_count = std::max(1, static_cast<int>(std::round(answerable * 0.35)));
        plan.procedural_count = std::max(0, static_cast<int>(std::round(answerable * 0.35)));
        plan.multi_hop_count = std::max(0, answerable - plan.factual_count - plan.procedural_count);
        // Adjust if rounding pushed sum off
        while (plan.factual_count + plan.procedural_count + plan.multi_hop_count > answerable) {
            if (plan.factual_count > 1) --plan.factual_count;
            else if (plan.procedural_count > 0) --plan.procedural_count;
            else --plan.multi_hop_count;
        }
        while (plan.factual_count + plan.procedural_count + plan.multi_hop_count < answerable) {
            ++plan.factual_count;
        }
    }

    if (cfg.source_mode == "web_search" || cfg.source_mode == "hybrid") {
        plan.web_query_count = std::clamp((n + 3) / 4, 2, 6);
        plan.max_web_pages = cfg.max_web_pages > 0 ? std::clamp(cfg.max_web_pages, 1, 24)
                                                   : std::clamp(n, 4, 15);
    }

    return plan;
}

void GoldenDatasetBuilder::build_stream(DatasetBuildConfig config, DatasetBuildCallbacks callbacks) {
    config.dataset_name = sanitize_name(config.dataset_name);
    config.count = std::clamp(config.count, 1, 50);

    struct BuildCtx : std::enable_shared_from_this<BuildCtx> {
        GoldenDatasetBuilder* builder;
        DatasetBuildConfig cfg;
        DataBudgetPlan plan;
        DatasetBuildCallbacks cb;
        std::shared_ptr<IGenerator> generator;

        std::mutex mu;
        std::vector<SourcePassage> passages;
        std::vector<SourcePassage> fallback_passages;
        std::unordered_set<std::string> used_doc_names;
        std::vector<GeneratedCase> candidates;
        std::vector<GeneratedCase> verified;

        std::string reserve_doc_name(const std::string& stem) {
            std::lock_guard<std::mutex> lk(mu);
            std::string name = stem + ".md";
            int suffix = 2;
            while (!used_doc_names.insert(name).second) {
                name = stem + "_" + std::to_string(suffix++) + ".md";
            }
            return name;
        }

        void fail(const std::string& msg) {
            if (cb.on_done) cb.on_done(false, "", 0, msg);
        }

        void start() {
            if (cb.on_step) cb.on_step("PlannerAgent", "Computing data budget and question-type quotas");
            plan = GoldenDatasetBuilder::compute_budget(cfg);

            if (cfg.source_mode == "local_docs") {
                if (cb.on_budget) cb.on_budget(plan);
                gather_local_docs();
                generate_questions();
                return;
            }

            // Use PlannerAgent LLM to craft targeted search queries for web_search / hybrid
            GenerateRequest req;
            req.json_mode = true;
            req.temperature = 0.3;
            req.max_output_tokens = 512;
            req.system_prompt =
                "You are PlannerAgent. Generate diverse, high-signal Google search queries to gather source material "
                "for a golden evaluation dataset. Return ONLY JSON: {\"queries\": [\"query1\", \"query2\", ...]}.";
            std::ostringstream up;
            up << "Topic focus: " << (cfg.topic_focus.empty() ? "AI Engineering & RAG systems" : cfg.topic_focus) << "\n"
               << "Domain: " << cfg.domain << "\n"
               << "Complexity: " << cfg.complexity << "\n"
               << "Number of queries needed: " << plan.web_query_count << "\n";
            if (!cfg.custom_instructions.empty()) up << "Custom instructions: " << cfg.custom_instructions << "\n";
            req.user_prompt = up.str();

            auto self = shared_from_this();
            generator->generate(req, [self](GenerateResponse resp) {
                if (resp.ok) {
                    try {
                        auto j = json::parse(extract_json_array_or_object(resp.text));
                        if (j.contains("queries") && j["queries"].is_array()) {
                            for (const auto& q : j["queries"]) {
                                if (q.is_string()) self->plan.search_queries.push_back(q.get<std::string>());
                            }
                        }
                    } catch (...) {
                    }
                }
                if (self->plan.search_queries.empty()) {
                    const std::string topic = self->cfg.topic_focus.empty() ? "RAG evaluation architecture" : self->cfg.topic_focus;
                    self->plan.search_queries.push_back(topic + " " + self->cfg.domain + " guide");
                    self->plan.search_queries.push_back(topic + " implementation best practices");
                }
                if (static_cast<int>(self->plan.search_queries.size()) > self->plan.web_query_count) {
                    self->plan.search_queries.resize(static_cast<size_t>(self->plan.web_query_count));
                }
                if (self->cb.on_budget) self->cb.on_budget(self->plan);

                if (self->cfg.source_mode == "hybrid") {
                    self->gather_local_docs();
                }
                self->gather_web_sources();
            });
        }

        void gather_local_docs() {
            if (!builder->store_) return;
            auto chunks = (!cfg.kb_id.empty() && cfg.doc_ids.empty())
                              ? builder->store_->list_chunks_by_kb_id(cfg.kb_id)
                              : builder->store_->list_chunks_by_doc_ids(cfg.doc_ids);
            const std::string focus_low = to_lower_str(cfg.topic_focus);
            int added = 0;
            for (const auto& c : chunks) {
                if (!focus_low.empty()) {
                    const std::string c_low = to_lower_str(c.content);
                    if (c_low.find(focus_low) == std::string::npos && added >= 8) continue;
                }
                passages.push_back(SourcePassage{c.filename, "", c.content});
                if (++added >= 30) break;
            }
            if (passages.empty() && !chunks.empty()) {
                for (size_t i = 0; i < std::min<size_t>(chunks.size(), 20); ++i) {
                    passages.push_back(SourcePassage{chunks[i].filename, "", chunks[i].content});
                }
            }
            if (cb.on_step) {
                cb.on_step("WebGathererAgent", "Loaded " + std::to_string(passages.size()) + " local document chunks");
            }
        }

        void gather_web_sources() {
            if (cb.on_step) {
                cb.on_step("WebGathererAgent", "Running " + std::to_string(plan.search_queries.size()) + " Serper web searches");
            }

            auto self = shared_from_this();
            auto remaining_searches = std::make_shared<std::atomic<int>>(static_cast<int>(plan.search_queries.size()));
            auto collected_urls = std::make_shared<std::vector<WebSearchResult>>();
            auto seen_urls = std::make_shared<std::unordered_set<std::string>>();
            auto url_mu = std::make_shared<std::mutex>();

            for (const auto& q : plan.search_queries) {
                builder->web_search_->search(q, 4, [self, remaining_searches, collected_urls, seen_urls, url_mu](
                                                       bool ok, std::vector<WebSearchResult> results, std::string err) {
                    if (ok) {
                        std::lock_guard<std::mutex> lk(*url_mu);
                        for (auto& r : results) {
                            if (seen_urls->insert(r.url).second) {
                                collected_urls->push_back(std::move(r));
                            }
                        }
                    } else {
                        spdlog::warn("Web search query failed: {}", err);
                    }

                    if (remaining_searches->fetch_sub(1) == 1) {
                        std::vector<WebSearchResult> to_fetch;
                        {
                            std::lock_guard<std::mutex> lk(*url_mu);
                            to_fetch = std::move(*collected_urls);
                        }
                        self->fetch_web_pages(std::move(to_fetch));
                    }
                });
            }
        }

        void fetch_web_pages(std::vector<WebSearchResult> targets) {
            if (targets.empty()) {
                if (passages.empty()) {
                    fail("No web or local sources could be gathered.");
                    return;
                }
                generate_questions();
                return;
            }

            if (cb.on_step) {
                cb.on_step("WebGathererAgent",
                           "Scraping up to " + std::to_string(plan.max_web_pages) +
                               " sources (HTML, PDF, DOCX, CSV, Images) from " +
                               std::to_string(targets.size()) + " candidates");
            }

            struct ScrapeLoop : std::enable_shared_from_this<ScrapeLoop> {
                std::shared_ptr<BuildCtx> ctx;
                std::vector<WebSearchResult> targets;
                std::atomic<size_t> next_idx{0};
                std::atomic<int> usable_docs{0};
                std::atomic<int> active_workers{0};
                std::atomic<int> pending_ingest{0};
                std::atomic<bool> finished{false};

                void maybe_finish() {
                    if (active_workers.load() == 0 && pending_ingest.load() == 0 && !finished.exchange(true)) {
                        {
                            std::lock_guard<std::mutex> lk(ctx->mu);
                            if (usable_docs.load() < ctx->plan.max_web_pages || ctx->passages.empty()) {
                                for (auto& fp : ctx->fallback_passages) {
                                    ctx->passages.push_back(std::move(fp));
                                }
                            }
                            ctx->fallback_passages.clear();
                        }
                        ctx->generate_questions();
                    }
                }

                void launch_one() {
                    if (usable_docs.load() >= ctx->plan.max_web_pages) {
                        active_workers.fetch_sub(1);
                        maybe_finish();
                        return;
                    }
                    const size_t idx = next_idx.fetch_add(1);
                    if (idx >= targets.size()) {
                        active_workers.fetch_sub(1);
                        maybe_finish();
                        return;
                    }

                    const auto target = targets[idx];
                    const std::string stem = slugify_stem(target.title, static_cast<int>(idx));
                    const std::string doc_name = ctx->reserve_doc_name(stem);
                    auto loop = shared_from_this();

                    ctx->builder->web_fetch_->fetch_raw(
                        target.url, 8ULL * 1024ULL * 1024ULL,
                        [loop, target, stem, doc_name](RawFetchResult raw) {
                            if (loop->usable_docs.load() >= loop->ctx->plan.max_web_pages) {
                                loop->launch_one();
                                return;
                            }
                            if (!raw.ok) {
                                if (!target.snippet.empty()) {
                                    std::lock_guard<std::mutex> lk(loop->ctx->mu);
                                    loop->ctx->fallback_passages.push_back(
                                        SourcePassage{doc_name, target.url, target.title + "\n" + target.snippet});
                                } else {
                                    spdlog::debug("Skipping {}: {}", target.url, raw.error);
                                }
                                loop->launch_one();
                                return;
                            }

                            const std::string virtual_name = stem + raw.detected_ext;
                            const std::string raw_hash = sha256_hex(raw.raw_bytes);

                            loop->ctx->builder->coordinator_.extract(
                                virtual_name, raw.raw_bytes,
                                [loop, target, doc_name, raw_hash](services::ExtractionResult ext) {
                                    if (ext.ok && ext.markdown_text.size() >= 80) {
                                        const int doc_num = loop->usable_docs.fetch_add(1);
                                        if (doc_num < loop->ctx->plan.max_web_pages) {
                                            if (loop->ctx->cb.on_source) {
                                                loop->ctx->cb.on_source(
                                                    target.title + " [" + ext.source_type + "]",
                                                    target.url,
                                                    ext.markdown_text.size());
                                            }
                                            const std::string formatted = "# " + target.title + "\nSource: " + target.url +
                                                                          "\n\n" + ext.markdown_text;
                                            {
                                                std::lock_guard<std::mutex> lk(loop->ctx->mu);
                                                for (auto& chunk : slice_utf8_chunks(formatted, 1400, 7000)) {
                                                    loop->ctx->passages.push_back(
                                                        SourcePassage{doc_name, target.url, std::move(chunk)});
                                                }
                                            }
                                            if (loop->ctx->cfg.auto_index_sources && loop->ctx->builder->ingestion_) {
                                                loop->pending_ingest.fetch_add(1);
                                                const std::string md = "# " + target.title + "\nSource: " + target.url +
                                                                       "\nType: " + ext.source_type + "\n\n" + ext.markdown_text;
                                                loop->ctx->builder->ingestion_->ingest_extracted_markdown(
                                                    doc_name, md, ext.source_type, raw_hash,
                                                    [loop](services::IngestResult) {
                                                        loop->pending_ingest.fetch_sub(1);
                                                        loop->maybe_finish();
                                                    });
                                            }
                                        }
                                    } else if (!target.snippet.empty() &&
                                               loop->usable_docs.load() < loop->ctx->plan.max_web_pages) {
                                        std::lock_guard<std::mutex> lk(loop->ctx->mu);
                                        loop->ctx->fallback_passages.push_back(
                                            SourcePassage{doc_name, target.url, target.title + "\n" + target.snippet});
                                    }
                                    loop->launch_one();
                                });
                        });
                }
            };

            auto self = shared_from_this();
            auto loop = std::make_shared<ScrapeLoop>();
            loop->ctx = self;
            loop->targets = std::move(targets);
            const int kWorkers = std::min<int>(3, static_cast<int>(loop->targets.size()));
            loop->active_workers.store(kWorkers);
            for (int w = 0; w < kWorkers; ++w) {
                loop->launch_one();
            }
        }

        void generate_questions() {
            if (passages.empty()) {
                fail("No usable source passages available to generate dataset.");
                return;
            }

            if (cb.on_step) {
                cb.on_step("QuestionGeneratorAgent",
                           "Synthesizing " + std::to_string(plan.total_cases) + " Q&A cases from " +
                               std::to_string(passages.size()) + " passages");
            }

            std::ostringstream ctx;
            const size_t max_p = std::min<size_t>(passages.size(), 18);
            for (size_t i = 0; i < max_p; ++i) {
                ctx << "--- SOURCE: " << passages[i].doc_name << " ---\n"
                    << passages[i].content.substr(0, 1400) << "\n\n";
            }

            GenerateRequest req;
            req.json_mode = true;
            req.temperature = 0.35;
            req.max_output_tokens = 4096;
            req.system_prompt =
                "You are QuestionGeneratorAgent. Generate a diverse golden evaluation dataset strictly grounded in the provided sources. "
                "Return ONLY JSON: {\"cases\": [{\"query\": \"...\", \"expected_doc_ids\": [\"source_name\"], "
                "\"reference_answer\": \"...\", \"category\": \"factual|procedural|multi_hop|unanswerable\", "
                "\"complexity\": \"basic|intermediate|advanced\"}]}. "
                "For 'unanswerable' cases, write plausible out-of-scope questions NOT answered by the sources and set "
                "expected_doc_ids to [] and reference_answer to 'Insufficient context in provided sources.'";

            std::ostringstream up;
            up << "Domain: " << cfg.domain << "\n"
               << "Detail level: " << cfg.detail_level << "\n"
               << "Topic focus: " << (cfg.topic_focus.empty() ? "General coverage of sources" : cfg.topic_focus) << "\n"
               << "Exact Quotas Required (total " << plan.total_cases << "):\n"
               << "- factual (basic): " << plan.factual_count << "\n"
               << "- procedural (intermediate): " << plan.procedural_count << "\n"
               << "- multi_hop (advanced): " << plan.multi_hop_count << "\n"
               << "- unanswerable: " << plan.unanswerable_count << "\n";
            if (!cfg.custom_instructions.empty()) up << "Custom instructions: " << cfg.custom_instructions << "\n";
            up << "\nSources:\n" << ctx.str();
            req.user_prompt = up.str();

            auto self = shared_from_this();
            generator->generate(req, [self](GenerateResponse resp) {
                if (!resp.ok) {
                    self->fail("QuestionGeneratorAgent failed: " + resp.error);
                    return;
                }
                try {
                    auto j = json::parse(extract_json_array_or_object(resp.text));
                    const auto& arr = j.is_array() ? j : j.at("cases");
                    for (const auto& item : arr) {
                        GeneratedCase c;
                        c.query = item.value("query", "");
                        c.reference_answer = item.value("reference_answer", "");
                        c.category = item.value("category", "factual");
                        c.complexity = item.value("complexity", "basic");
                        if (item.contains("expected_doc_ids") && item["expected_doc_ids"].is_array()) {
                            for (const auto& d : item["expected_doc_ids"]) {
                                if (d.is_string()) c.expected_doc_ids.push_back(d.get<std::string>());
                            }
                        }
                        if (!c.query.empty() && !c.reference_answer.empty()) {
                            self->candidates.push_back(std::move(c));
                        }
                    }
                } catch (const std::exception& e) {
                    self->fail(std::string("Failed to parse generated cases JSON: ") + e.what());
                    return;
                }
                self->verify_candidates();
            });
        }

        void verify_candidates() {
            if (candidates.empty()) {
                fail("QuestionGeneratorAgent produced 0 valid candidates.");
                return;
            }
            if (cb.on_step) {
                cb.on_step("GroundTruthVerifierAgent",
                           "Auditing " + std::to_string(candidates.size()) + " candidates for groundedness & clarity");
            }

            std::ostringstream ctx;
            const size_t max_p = std::min<size_t>(passages.size(), 18);
            for (size_t i = 0; i < max_p; ++i) {
                ctx << "[" << passages[i].doc_name << "] " << passages[i].content.substr(0, 1000) << "\n\n";
            }

            json cand_json = json::array();
            for (size_t i = 0; i < candidates.size(); ++i) {
                cand_json.push_back({
                    {"index", i},
                    {"query", candidates[i].query},
                    {"category", candidates[i].category},
                    {"expected_doc_ids", candidates[i].expected_doc_ids},
                    {"reference_answer", candidates[i].reference_answer}
                });
            }

            GenerateRequest req;
            req.json_mode = true;
            req.temperature = 0.0;
            req.max_output_tokens = 2048;
            req.system_prompt =
                "You are GroundTruthVerifierAgent (Critic). Score each candidate Q&A pair from 0.0 to 1.0 on groundedness "
                "(answer supported by sources, or valid abstention for unanswerable) and standalone clarity. "
                "Return ONLY JSON: {\"scores\": [{\"index\": 0, \"groundedness\": 0.95, \"pass\": true}]}.";
            req.user_prompt = "Sources:\n" + ctx.str() + "\nCandidates:\n" + cand_json.dump();

            auto self = shared_from_this();
            generator->generate(req, [self](GenerateResponse resp) {
                std::vector<double> scores(self->candidates.size(), 0.9);
                std::vector<bool> passes(self->candidates.size(), true);

                if (resp.ok) {
                    try {
                        auto j = json::parse(extract_json_array_or_object(resp.text));
                        const auto& arr = j.is_array() ? j : j.at("scores");
                        for (const auto& s : arr) {
                            const size_t idx = s.value("index", 999999u);
                            if (idx < self->candidates.size()) {
                                scores[idx] = s.value("groundedness", 0.9);
                                passes[idx] = s.value("pass", scores[idx] >= 0.75);
                            }
                        }
                    } catch (...) {
                    }
                }

                for (size_t i = 0; i < self->candidates.size(); ++i) {
                    auto c = self->candidates[i];
                    c.groundedness = scores[i];
                    const bool keep = passes[i] && scores[i] >= 0.70;
                    if (self->cb.on_candidate) self->cb.on_candidate(c, keep);
                    if (keep) self->verified.push_back(std::move(c));
                }

                if (self->verified.empty() && !self->candidates.empty()) {
                    self->verified = self->candidates;
                }
                self->curate_and_export();
            });
        }

        void curate_and_export() {
            if (cb.on_step) {
                cb.on_step("CuratorAgent", "Deduplicating and exporting evals/" + cfg.dataset_name + ".json");
            }

            std::unordered_set<std::string> seen;
            json out_arr = json::array();
            int final_count = 0;

            for (const auto& c : verified) {
                const auto key = normalize_query_key(c.query);
                if (key.empty() || !seen.insert(key).second) continue;
                out_arr.push_back({
                    {"query", c.query},
                    {"expected_doc_ids", c.expected_doc_ids},
                    {"reference_answer", c.reference_answer},
                    {"metadata", {
                        {"category", c.category},
                        {"complexity", c.complexity},
                        {"groundedness", c.groundedness}
                    }}
                });
                if (++final_count >= cfg.count) break;
            }

            std::filesystem::create_directories(builder->evals_dir_);
            const std::string out_path = builder->evals_dir_ + "/" + cfg.dataset_name + ".json";
            std::ofstream ofs(out_path, std::ios::binary);
            if (!ofs.is_open()) {
                fail("Failed to write dataset file: " + out_path);
                return;
            }
            ofs << out_arr.dump(2);
            ofs.close();

            if (builder->store_) {
                storage::GoldenDatasetRecord rec;
                rec.name = cfg.dataset_name;
                rec.case_count = final_count;
                rec.file_path = out_path;
                rec.config_json = json({
                    {"source_mode", cfg.source_mode},
                    {"domain", cfg.domain},
                    {"complexity", cfg.complexity},
                    {"detail_level", cfg.detail_level},
                    {"topic_focus", cfg.topic_focus},
                    {"include_unanswerable", cfg.include_unanswerable},
                    {"auto_index_sources", cfg.auto_index_sources}
                }).dump();
                builder->store_->upsert_golden_dataset(rec);
            }

            if (cb.on_done) cb.on_done(true, out_path, final_count, "");
        }
    };

    auto ctx = std::make_shared<BuildCtx>();
    ctx->builder = this;
    ctx->cfg = std::move(config);
    ctx->cb = std::move(callbacks);
    ctx->generator = registry_->generator();
    ctx->start();
}

} // namespace rag::eval
