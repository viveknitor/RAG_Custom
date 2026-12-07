#include "services/kb_builder.hpp"
#include "rag/hash_utils.hpp"
#include "rag/utf8_utils.hpp"

#include <drogon/utils/Utilities.h>
#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <filesystem>
#include <mutex>
#include <sstream>
#include <unordered_set>

namespace rag::services {

using json = nlohmann::json;

namespace {

struct CandidateTarget {
    std::string title;
    std::string url;
    std::string snippet;
    bool is_seed = false;
};

struct GatheredSource {
    std::string doc_name;
    std::string title;
    std::string url;
    std::string source_type;
    std::string raw_hash;
    std::string markdown_text;
    bool is_seed = false;
    SourceEvaluation eval;
};

std::string trim_str(const std::string& s) {
    const auto first = s.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) return "";
    const auto last = s.find_last_not_of(" \t\r\n");
    return s.substr(first, last - first + 1);
}

std::string to_lower_ascii(const std::string& s) {
    std::string out = s;
    for (char& c : out) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return out;
}

bool is_http_url(const std::string& url) {
    const auto low = to_lower_ascii(url);
    return low.rfind("http://", 0) == 0 || low.rfind("https://", 0) == 0;
}

std::string extract_host(const std::string& raw) {
    std::string s = to_lower_ascii(trim_str(raw));
    auto pos = s.find("://");
    if (pos != std::string::npos) s = s.substr(pos + 3);
    auto slash = s.find_first_of("/?#");
    if (slash != std::string::npos) s.resize(slash);
    auto colon = s.find(':');
    if (colon != std::string::npos) s.resize(colon);
    if (s.rfind("www.", 0) == 0) s = s.substr(4);
    return s;
}

bool domain_matches(const std::string& url, const std::vector<std::string>& domains) {
    const std::string host = extract_host(url);
    if (host.empty()) return false;
    for (const auto& raw_dom : domains) {
        const std::string dom = extract_host(raw_dom);
        if (dom.empty()) continue;
        if (host == dom) return true;
        if (host.size() > dom.size() + 1 &&
            host.compare(host.size() - dom.size(), dom.size(), dom) == 0 &&
            host[host.size() - dom.size() - 1] == '.') {
            return true;
        }
    }
    return false;
}

std::string title_from_url(const std::string& url, int idx) {
    std::string clean = url;
    auto qpos = clean.find_first_of("?#");
    if (qpos != std::string::npos) clean.resize(qpos);
    while (!clean.empty() && clean.back() == '/') clean.pop_back();
    auto slash = clean.rfind('/');
    std::string tail = (slash != std::string::npos && slash + 1 < clean.size())
                           ? clean.substr(slash + 1)
                           : extract_host(url);
    auto dot = tail.rfind('.');
    if (dot != std::string::npos && dot > 0) tail = tail.substr(0, dot);
    for (char& c : tail) {
        if (c == '-' || c == '_') c = ' ';
    }
    tail = trim_str(tail);
    return tail.empty() ? ("Web Source " + std::to_string(idx + 1)) : tail;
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
    if (slug.empty()) slug = "kb_source_" + std::to_string(idx);
    return "web_" + slug;
}

std::string utf8_prefix(const std::string& text, size_t max_bytes) {
    if (text.size() <= max_bytes) return rag::sanitize_utf8(text);
    size_t cut = max_bytes;
    while (cut > 0 && (static_cast<unsigned char>(text[cut]) & 0xC0) == 0x80) {
        --cut;
    }
    return rag::sanitize_utf8(text.substr(0, cut));
}

std::string extract_json_object_or_array(const std::string& raw) {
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

} // namespace

KnowledgeBaseBuilder::KnowledgeBaseBuilder(std::shared_ptr<ModelRegistry> registry,
                                           std::shared_ptr<storage::SqliteStore> store,
                                           std::shared_ptr<IngestionService> ingestion,
                                           std::string serper_api_key,
                                           std::shared_ptr<eval::WebSearchClient> web_search,
                                           std::shared_ptr<eval::WebFetchClient> web_fetch)
    : registry_(std::move(registry)),
      store_(std::move(store)),
      ingestion_(std::move(ingestion)),
      web_search_(web_search ? std::move(web_search) : std::make_shared<eval::WebSearchClient>(std::move(serper_api_key))),
      web_fetch_(web_fetch ? std::move(web_fetch) : std::make_shared<eval::WebFetchClient>()),
      coordinator_(registry_) {}

std::string KnowledgeBaseBuilder::sanitize_id(const std::string& raw) {
    std::string out;
    for (char c : raw) {
        if (std::isalnum(static_cast<unsigned char>(c)) || c == '_' || c == '-') {
            out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
        } else if (c == ' ') {
            out.push_back('_');
        }
    }
    if (out.empty()) out = "kb_" + drogon::utils::getUuid().substr(0, 8);
    return out;
}

KBBudgetPlan KnowledgeBaseBuilder::compute_budget(const KBBuildConfig& cfg) {
    KBBudgetPlan plan;
    plan.kb_id = cfg.kb_id;
    plan.kb_name = cfg.kb_name;

    int seed_count = 0;
    for (const auto& u : cfg.seed_urls) {
        if (is_http_url(trim_str(u))) ++seed_count;
    }
    plan.seed_url_count = seed_count;

    int default_sources = 10;
    int default_queries = 3;
    if (cfg.depth == "quick") {
        default_sources = 5;
        default_queries = 2;
    } else if (cfg.depth == "deep") {
        default_sources = 18;
        default_queries = 5;
    }

    if (cfg.source_mode == "urls_only") {
        plan.max_sources = cfg.max_sources > 0 ? std::clamp(cfg.max_sources, 1, 30) : std::max(1, seed_count);
        plan.web_query_count = 0;
    } else {
        plan.max_sources = cfg.max_sources > 0 ? std::clamp(cfg.max_sources, 1, 30) : default_sources;
        plan.web_query_count = cfg.max_sources > 0 ? std::clamp((plan.max_sources + 2) / 3, 2, 6) : default_queries;
    }

    return plan;
}

void KnowledgeBaseBuilder::build_stream(KBBuildConfig config, KBBuildCallbacks callbacks) {
    struct BuildCtx : std::enable_shared_from_this<BuildCtx> {
        KnowledgeBaseBuilder* builder;
        KBBuildConfig cfg;
        KBBudgetPlan plan;
        KBBuildCallbacks cb;
        std::shared_ptr<IGenerator> generator;

        std::string target_kb_id;
        std::string target_kb_name;
        std::string effective_topic;

        std::mutex mu;
        std::unordered_set<std::string> used_doc_names;
        std::vector<GatheredSource> gathered;
        std::vector<GatheredSource> accepted;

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
            if (cb.on_done) cb.on_done(false, target_kb_id, target_kb_name, 0, 0, "", msg);
        }

        void ensure_kb_exists() {
            if (!builder->store_) return;
            if (!cfg.kb_id.empty()) {
                if (auto existing = builder->store_->get_knowledge_base(cfg.kb_id)) {
                    target_kb_id = existing->id;
                    target_kb_name = existing->name;
                    for (const auto& d : builder->store_->list_documents(target_kb_id)) {
                        used_doc_names.insert(d.filename);
                    }
                    return;
                }
                target_kb_id = KnowledgeBaseBuilder::sanitize_id(cfg.kb_id);
                target_kb_name = cfg.kb_name.empty() ? cfg.kb_id : cfg.kb_name;
            } else {
                const std::string requested_name = trim_str(cfg.kb_name);
                if (!requested_name.empty()) {
                    if (auto existing = builder->store_->get_knowledge_base_by_name(requested_name)) {
                        target_kb_id = existing->id;
                        target_kb_name = existing->name;
                        for (const auto& d : builder->store_->list_documents(target_kb_id)) {
                            used_doc_names.insert(d.filename);
                        }
                        return;
                    }
                }
                target_kb_id = "kb_" + drogon::utils::getUuid().substr(0, 8);
                target_kb_name = requested_name.empty()
                                     ? ("KB: " + (effective_topic.empty() ? target_kb_id : effective_topic))
                                     : requested_name;
            }

            storage::KnowledgeBaseRecord rec;
            rec.id = target_kb_id;
            rec.name = target_kb_name;
            rec.description = cfg.description;
            rec.topic_focus = effective_topic;
            rec.config_json = json({
                {"source_mode", cfg.source_mode},
                {"domain", cfg.domain},
                {"depth", cfg.depth},
                {"topic_focus", effective_topic},
                {"min_relevance_score", cfg.min_relevance_score},
                {"strict_relevance_filter", cfg.strict_relevance_filter}
            }).dump();
            builder->store_->upsert_knowledge_base(rec);
        }

        void start() {
            ensure_kb_exists();
            effective_topic = trim_str(cfg.topic_focus);
            if (effective_topic.empty() && builder->store_) {
                if (auto kb = builder->store_->get_knowledge_base(target_kb_id)) {
                    effective_topic = trim_str(kb->topic_focus);
                }
            }
            if (effective_topic.empty()) effective_topic = trim_str(target_kb_name);

            plan = KnowledgeBaseBuilder::compute_budget(cfg);
            plan.kb_id = target_kb_id;
            plan.kb_name = target_kb_name;

            std::vector<CandidateTarget> seed_targets;
            std::unordered_set<std::string> seen_urls;
            for (const auto& raw_u : cfg.seed_urls) {
                const std::string u = trim_str(raw_u);
                if (is_http_url(u) && seen_urls.insert(u).second) {
                    const int idx = static_cast<int>(seed_targets.size());
                    seed_targets.push_back(CandidateTarget{title_from_url(u, idx), u, "", true});
                }
            }

            if (cfg.source_mode == "urls_only") {
                if (seed_targets.empty()) {
                    fail("At least one valid http(s) Seed URL is required when source_mode is 'urls_only'.");
                    return;
                }
                if (cb.on_step) {
                    cb.on_step("KBPlannerAgent", "Queued " + std::to_string(seed_targets.size()) + " direct Seed URL(s) for " + target_kb_name);
                }
                if (cb.on_plan) cb.on_plan(plan);
                fetch_web_pages(std::move(seed_targets));
                return;
            }

            if (effective_topic.empty() && seed_targets.empty()) {
                fail("Provide a Topic Focus or at least one Seed URL to build a Knowledge Base.");
                return;
            }

            if (cb.on_step) {
                cb.on_step("KBPlannerAgent",
                           "Planning subtopics and up to " + std::to_string(plan.web_query_count) +
                               " search queries for '" + target_kb_name + "'");
            }

            GenerateRequest req;
            req.json_mode = true;
            req.temperature = 0.3;
            req.max_output_tokens = 768;
            req.system_prompt =
                "You are KBPlannerAgent. Given a topic for a Retrieval-Augmented Generation Knowledge Base, "
                "break it into 2-5 crisp subtopics and generate diverse, high-signal Google search queries to gather "
                "authoritative documentation and technical articles. Return ONLY JSON: "
                "{\"subtopics\": [\"...\"], \"queries\": [\"...\"]}.";

            std::ostringstream up;
            up << "Topic focus: " << (effective_topic.empty() ? "RAG Engineering" : effective_topic) << "\n"
               << "Domain: " << cfg.domain << "\n"
               << "Depth: " << cfg.depth << "\n"
               << "Number of queries needed: " << plan.web_query_count << "\n";
            if (!cfg.include_domains.empty()) {
                up << "Preferred domains (use site: when appropriate): ";
                for (size_t i = 0; i < cfg.include_domains.size(); ++i) {
                    if (i > 0) up << ", ";
                    up << cfg.include_domains[i];
                }
                up << "\n";
            }
            if (!cfg.custom_instructions.empty()) {
                up << "Custom instructions: " << cfg.custom_instructions << "\n";
            }
            req.user_prompt = up.str();

            auto self = shared_from_this();
            generator->generate(req, [self, seed_targets = std::move(seed_targets), seen_urls = std::move(seen_urls)](GenerateResponse resp) mutable {
                if (resp.ok) {
                    try {
                        auto j = json::parse(extract_json_object_or_array(resp.text));
                        if (j.contains("subtopics") && j["subtopics"].is_array()) {
                            for (const auto& st : j["subtopics"]) {
                                if (st.is_string()) self->plan.subtopics.push_back(st.get<std::string>());
                            }
                        }
                        if (j.contains("queries") && j["queries"].is_array()) {
                            for (const auto& q : j["queries"]) {
                                if (q.is_string()) self->plan.search_queries.push_back(q.get<std::string>());
                            }
                        }
                    } catch (...) {
                    }
                }

                if (self->plan.search_queries.empty()) {
                    const std::string topic = self->effective_topic.empty() ? "RAG architecture" : self->effective_topic;
                    self->plan.search_queries.push_back(topic + " documentation guide");
                    self->plan.search_queries.push_back(topic + " implementation best practices");
                }
                if (static_cast<int>(self->plan.search_queries.size()) > self->plan.web_query_count) {
                    self->plan.search_queries.resize(static_cast<size_t>(self->plan.web_query_count));
                }
                if (self->cb.on_plan) self->cb.on_plan(self->plan);

                self->gather_web_sources(std::move(seed_targets), std::move(seen_urls));
            });
        }

        void gather_web_sources(std::vector<CandidateTarget> seed_targets,
                                std::unordered_set<std::string> seen_urls) {
            if (cb.on_step) {
                cb.on_step("WebGathererAgent",
                           "Running " + std::to_string(plan.search_queries.size()) + " web searches" +
                               (seed_targets.empty() ? "" : (" + " + std::to_string(seed_targets.size()) + " seed URL(s)")));
            }

            auto self = shared_from_this();
            auto remaining = std::make_shared<std::atomic<int>>(static_cast<int>(plan.search_queries.size()));
            auto collected = std::make_shared<std::vector<CandidateTarget>>(std::move(seed_targets));
            auto seen = std::make_shared<std::unordered_set<std::string>>(std::move(seen_urls));
            auto url_mu = std::make_shared<std::mutex>();

            for (const auto& q : plan.search_queries) {
                builder->web_search_->search(q, 5, [self, remaining, collected, seen, url_mu](
                                                       bool ok, std::vector<eval::WebSearchResult> results, std::string err) {
                    if (ok) {
                        std::lock_guard<std::mutex> lk(*url_mu);
                        for (auto& r : results) {
                            if (!is_http_url(r.url)) continue;
                            if (!self->cfg.exclude_domains.empty() && domain_matches(r.url, self->cfg.exclude_domains)) {
                                continue;
                            }
                            if (!self->cfg.include_domains.empty() && !domain_matches(r.url, self->cfg.include_domains)) {
                                continue;
                            }
                            if (seen->insert(r.url).second) {
                                collected->push_back(CandidateTarget{std::move(r.title), std::move(r.url), std::move(r.snippet), false});
                            }
                        }
                    } else {
                        spdlog::warn("KB web search failed: {}", err);
                    }

                    if (remaining->fetch_sub(1) == 1) {
                        std::vector<CandidateTarget> to_fetch;
                        {
                            std::lock_guard<std::mutex> lk(*url_mu);
                            to_fetch = std::move(*collected);
                        }
                        self->fetch_web_pages(std::move(to_fetch));
                    }
                });
            }
        }

        void fetch_web_pages(std::vector<CandidateTarget> targets) {
            if (targets.empty()) {
                fail("No candidate web URLs matched the search queries or domain filters.");
                return;
            }

            const int candidate_cap = std::min<int>(
                static_cast<int>(targets.size()),
                plan.max_sources + (cfg.strict_relevance_filter ? 4 : 0));

            if (cb.on_step) {
                cb.on_step("WebGathererAgent",
                           "Fetching & extracting up to " + std::to_string(candidate_cap) +
                               " candidate sources from " + std::to_string(targets.size()) + " URLs");
            }

            struct ScrapeLoop : std::enable_shared_from_this<ScrapeLoop> {
                std::shared_ptr<BuildCtx> ctx;
                std::vector<CandidateTarget> targets;
                int candidate_cap = 10;
                std::atomic<size_t> next_idx{0};
                std::atomic<int> extracted_count{0};
                std::atomic<int> active_workers{0};
                std::atomic<bool> finished{false};

                void worker_done() {
                    if (active_workers.fetch_sub(1) == 1 && !finished.exchange(true)) {
                        ctx->curate_sources();
                    }
                }

                void launch_one() {
                    if (extracted_count.load() >= candidate_cap) {
                        worker_done();
                        return;
                    }
                    const size_t idx = next_idx.fetch_add(1);
                    if (idx >= targets.size()) {
                        worker_done();
                        return;
                    }

                    const auto target = targets[idx];
                    const std::string stem = slugify_stem(target.title, static_cast<int>(idx));
                    const std::string doc_name = ctx->reserve_doc_name(stem);
                    auto loop = shared_from_this();

                    ctx->builder->web_fetch_->fetch_raw(
                        target.url, 8ULL * 1024ULL * 1024ULL,
                        [loop, target, stem, doc_name](eval::RawFetchResult raw) {
                            if (loop->extracted_count.load() >= loop->candidate_cap) {
                                loop->worker_done();
                                return;
                            }
                            if (!raw.ok) {
                                if (target.is_seed && loop->ctx->cb.on_step) {
                                    loop->ctx->cb.on_step("WebGathererAgent",
                                                           "Skipped seed URL " + target.url + ": " + raw.error);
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
                                [loop, target, doc_name, raw_hash](ExtractionResult ext) {
                                    if (ext.ok && ext.markdown_text.size() >= 80) {
                                        const int slot = loop->extracted_count.fetch_add(1);
                                        if (slot < loop->candidate_cap) {
                                            GatheredSource src;
                                            src.doc_name = doc_name;
                                            src.title = target.title.empty() ? doc_name : target.title;
                                            src.url = target.url;
                                            src.source_type = ext.source_type;
                                            src.raw_hash = raw_hash;
                                            src.markdown_text = std::move(ext.markdown_text);
                                            src.is_seed = target.is_seed;
                                            std::lock_guard<std::mutex> lk(loop->ctx->mu);
                                            loop->ctx->gathered.push_back(std::move(src));
                                        }
                                    } else if (target.is_seed && loop->ctx->cb.on_step) {
                                        loop->ctx->cb.on_step(
                                            "IngestionCoordinatorAgent",
                                            "Seed URL had insufficient readable text: " + target.url);
                                    }
                                    loop->launch_one();
                                });
                        });
                }
            };

            auto loop = std::make_shared<ScrapeLoop>();
            loop->ctx = shared_from_this();
            loop->targets = std::move(targets);
            loop->candidate_cap = std::max(1, candidate_cap);
            const int kWorkers = std::min<int>(3, static_cast<int>(loop->targets.size()));
            loop->active_workers.store(kWorkers);
            for (int w = 0; w < kWorkers; ++w) {
                loop->launch_one();
            }
        }

        void curate_sources() {
            if (gathered.empty()) {
                fail("No usable web or URL sources could be extracted (all fetches failed or had < 80 chars).");
                return;
            }

            if (cb.on_step) {
                cb.on_step("SourceCuratorAgent",
                           "Auditing " + std::to_string(gathered.size()) +
                               " extracted sources for relevance & signal quality");
            }

            json cand_arr = json::array();
            for (size_t i = 0; i < gathered.size(); ++i) {
                cand_arr.push_back({
                    {"index", i},
                    {"title", rag::sanitize_utf8(gathered[i].title)},
                    {"url", gathered[i].url},
                    {"source_type", gathered[i].source_type},
                    {"is_seed", gathered[i].is_seed},
                    {"preview", utf8_prefix(gathered[i].markdown_text, 1200)}
                });
            }

            GenerateRequest req;
            req.json_mode = true;
            req.temperature = 0.0;
            req.max_output_tokens = 2048;
            req.system_prompt =
                "You are SourceCuratorAgent (Critic). Evaluate extracted web sources for inclusion in a RAG Knowledge Base. "
                "Score each source's relevance (0.0 to 1.0) to the target topic, classify quality as "
                "'high', 'boilerplate', 'off_topic', or 'paywall', provide a clean concise title and a 1-sentence summary, "
                "and set accept=true if it provides genuine informational value. Return ONLY JSON: "
                "{\"evaluations\": [{\"index\": 0, \"title\": \"...\", \"relevance\": 0.92, \"quality\": \"high\", \"accept\": true, \"summary\": \"...\"}]}.";

            std::ostringstream up;
            up << "Knowledge Base: " << target_kb_name << "\n"
               << "Topic focus: " << (effective_topic.empty() ? target_kb_name : effective_topic) << "\n"
               << "Domain: " << cfg.domain << "\n";
            if (!cfg.custom_instructions.empty()) {
                up << "Custom instructions: " << cfg.custom_instructions << "\n";
            }
            up << "\nCandidate sources:\n" << cand_arr.dump();
            req.user_prompt = up.str();

            auto self = shared_from_this();
            generator->generate(req, [self](GenerateResponse resp) {
                std::vector<double> rels(self->gathered.size(), 0.85);
                std::vector<std::string> qualities(self->gathered.size(), "high");
                std::vector<bool> llm_accepts(self->gathered.size(), true);
                std::vector<std::string> clean_titles(self->gathered.size());
                std::vector<std::string> summaries(self->gathered.size());

                for (size_t i = 0; i < self->gathered.size(); ++i) {
                    clean_titles[i] = self->gathered[i].title;
                }

                if (resp.ok) {
                    try {
                        auto j = json::parse(extract_json_object_or_array(resp.text));
                        const auto& arr = j.is_array() ? j : j.at("evaluations");
                        for (const auto& item : arr) {
                            const size_t idx = item.value("index", 999999u);
                            if (idx < self->gathered.size()) {
                                rels[idx] = std::clamp(item.value("relevance", 0.85), 0.0, 1.0);
                                qualities[idx] = item.value("quality", "high");
                                llm_accepts[idx] = item.value("accept", rels[idx] >= self->cfg.min_relevance_score);
                                const std::string t = trim_str(item.value("title", ""));
                                if (!t.empty()) clean_titles[idx] = t;
                                summaries[idx] = trim_str(item.value("summary", ""));
                            }
                        }
                    } catch (...) {
                    }
                }

                std::vector<GatheredSource> candidates_kept;
                for (size_t i = 0; i < self->gathered.size(); ++i) {
                    auto& src = self->gathered[i];
                    src.title = clean_titles[i];

                    bool keep = true;
                    if (src.is_seed) {
                        keep = !(qualities[i] == "paywall" && rels[i] < 0.20);
                    } else if (self->cfg.strict_relevance_filter) {
                        const bool good_quality = (qualities[i] != "boilerplate" &&
                                                   qualities[i] != "off_topic" &&
                                                   qualities[i] != "paywall");
                        keep = llm_accepts[i] && good_quality && (rels[i] >= self->cfg.min_relevance_score);
                    }

                    SourceEvaluation ev;
                    ev.title = src.title;
                    ev.url = src.url;
                    ev.source_type = src.source_type;
                    ev.chars = src.markdown_text.size();
                    ev.relevance = rels[i];
                    ev.quality = qualities[i];
                    ev.summary = summaries[i];
                    ev.accepted = keep;
                    ev.is_seed = src.is_seed;
                    src.eval = ev;

                    if (self->cb.on_source_evaluated) self->cb.on_source_evaluated(ev);
                    if (keep) candidates_kept.push_back(src);
                }

                std::sort(candidates_kept.begin(), candidates_kept.end(),
                          [](const GatheredSource& a, const GatheredSource& b) {
                              if (a.is_seed != b.is_seed) return a.is_seed > b.is_seed;
                              return a.eval.relevance > b.eval.relevance;
                          });

                if (static_cast<int>(candidates_kept.size()) > self->plan.max_sources) {
                    candidates_kept.resize(static_cast<size_t>(self->plan.max_sources));
                }

                self->accepted = std::move(candidates_kept);
                if (self->accepted.empty()) {
                    self->fail("All gathered sources were filtered out by SourceCuratorAgent (below relevance threshold). "
                               "Try broadening Topic Focus or disabling strict relevance filtering.");
                    return;
                }

                self->index_accepted_sources();
            });
        }

        void index_accepted_sources() {
            if (cb.on_step) {
                cb.on_step("KBIndexer",
                           "Chunking and embedding " + std::to_string(accepted.size()) +
                               " curated source(s) into '" + target_kb_name + "'");
            }

            if (!builder->ingestion_) {
                synthesize_overview(0, 0);
                return;
            }

            auto self = shared_from_this();
            auto remaining = std::make_shared<std::atomic<int>>(static_cast<int>(accepted.size()));
            auto indexed_docs = std::make_shared<std::atomic<int>>(0);
            auto total_chunks = std::make_shared<std::atomic<int>>(0);

            for (const auto& src : accepted) {
                const std::string md = "# " + src.title + "\nSource: " + src.url +
                                       "\nType: " + src.source_type + "\n\n" + src.markdown_text;
                const std::string src_url = src.url;
                builder->ingestion_->ingest_extracted_markdown(
                    src.doc_name, md, src.source_type, src.raw_hash,
                    [self, remaining, indexed_docs, total_chunks, src_url](IngestResult res) {
                        if (res.ok) {
                            indexed_docs->fetch_add(1);
                            total_chunks->fetch_add(res.chunk_count);
                            if (self->cb.on_source_indexed) {
                                self->cb.on_source_indexed(res.doc_id, res.filename, res.chunk_count, src_url);
                            }
                        } else {
                            spdlog::warn("Failed to index KB source {}: {}", res.filename, res.error);
                        }
                        if (remaining->fetch_sub(1) == 1) {
                            const int docs = indexed_docs->load();
                            const int chunks = total_chunks->load();
                            if (docs == 0) {
                                self->fail("All accepted sources failed during embedding/indexing.");
                                return;
                            }
                            self->synthesize_overview(docs, chunks);
                        }
                    },
                    target_kb_id,
                    src_url);
            }
        }

        void synthesize_overview(int indexed_docs, int total_chunks) {
            auto build_fallback_overview = [&]() {
                std::ostringstream oss;
                oss << "# " << target_kb_name << "\n\n";
                if (!effective_topic.empty()) {
                    oss << "**Topic Focus:** " << effective_topic << "\n\n";
                }
                oss << "## Indexed Sources (" << accepted.size() << ")\n\n";
                for (const auto& src : accepted) {
                    oss << "- **" << src.title << "** (`" << src.doc_name << "`, `" << src.source_type << "`)";
                    if (!src.eval.summary.empty()) oss << " — " << src.eval.summary;
                    if (!src.url.empty()) oss << " ([source](" << src.url << "))";
                    oss << "\n";
                }
                return oss.str();
            };

            if (!cfg.generate_overview) {
                const std::string ov = build_fallback_overview();
                if (builder->store_) builder->store_->update_knowledge_base_overview(target_kb_id, ov);
                if (cb.on_done) cb.on_done(true, target_kb_id, target_kb_name, indexed_docs, total_chunks, ov, "");
                return;
            }

            if (cb.on_step) {
                cb.on_step("OverviewSynthesizer", "Generating Knowledge Base summary & source index");
            }

            std::ostringstream src_list;
            for (const auto& src : accepted) {
                src_list << "- " << src.doc_name << " (" << src.title << ", " << src.url << "): "
                         << (src.eval.summary.empty() ? utf8_prefix(src.markdown_text, 240) : src.eval.summary)
                         << "\n";
            }

            GenerateRequest req;
            req.temperature = 0.2;
            req.max_output_tokens = 1024;
            req.system_prompt =
                "You are OverviewSynthesizer. Write a concise, helpful Markdown overview for a RAG Knowledge Base "
                "with sections: '## Scope', '## Key Concepts', and '## Source Catalog'. Keep it factual and grounded "
                "strictly in the listed sources.";
            req.user_prompt = "Knowledge Base: " + target_kb_name +
                              "\nTopic: " + effective_topic +
                              "\nSources:\n" + src_list.str();

            auto self = shared_from_this();
            generator->generate(req, [self, indexed_docs, total_chunks, fallback = build_fallback_overview()](GenerateResponse resp) {
                const std::string ov = (resp.ok && !trim_str(resp.text).empty()) ? resp.text : fallback;
                if (self->builder->store_) {
                    self->builder->store_->update_knowledge_base_overview(self->target_kb_id, ov);
                }
                if (self->cb.on_done) {
                    self->cb.on_done(true, self->target_kb_id, self->target_kb_name, indexed_docs, total_chunks, ov, "");
                }
            });
        }
    };

    auto ctx = std::make_shared<BuildCtx>();
    ctx->builder = this;
    ctx->cfg = std::move(config);
    ctx->cb = std::move(callbacks);
    ctx->generator = registry_->generator();
    ctx->start();
}

} // namespace rag::services
