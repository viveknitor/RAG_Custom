#include "services/ingestion_service.hpp"
#include "rag/hash_utils.hpp"

#include <drogon/utils/Utilities.h>
#include <spdlog/spdlog.h>

#include <unordered_map>

namespace rag::services {

namespace {

void resolve_chunk_embeddings(
    const std::shared_ptr<storage::SqliteStore>& store,
    const std::shared_ptr<IEmbedder>& embedder,
    const std::vector<std::string>& texts,
    std::function<void(bool ok, std::vector<std::vector<float>> vectors, std::string error)> cb) {
    const std::string model_id = embedder->model_id();
    const int expected_dim = embedder->dim();

    std::vector<std::vector<float>> cached_vecs(texts.size());
    std::vector<size_t> missing_indices;
    std::vector<std::string> missing_texts;
    std::vector<std::string> text_hashes(texts.size());

    for (size_t i = 0; i < texts.size(); ++i) {
        text_hashes[i] = sha256_hex(texts[i]);
        if (store && !text_hashes[i].empty()) {
            if (auto hit = store->get_cached_embedding(text_hashes[i], model_id)) {
                if (!hit->empty() && (expected_dim <= 0 || static_cast<int>(hit->size()) == expected_dim)) {
                    cached_vecs[i] = std::move(*hit);
                    continue;
                }
            }
        }
        missing_indices.push_back(i);
        missing_texts.push_back(texts[i]);
    }

    if (missing_texts.empty()) {
        cb(true, std::move(cached_vecs), "");
        return;
    }

    embedder->batch_embed(
        missing_texts,
        [store, model_id, cached_vecs = std::move(cached_vecs),
         missing_indices = std::move(missing_indices), text_hashes = std::move(text_hashes),
         cb = std::move(cb)](bool ok, std::vector<std::vector<float>> new_vecs, std::string err) mutable {
            if (!ok || new_vecs.size() != missing_indices.size()) {
                cb(false, {}, ok ? "Embedding count mismatch" : err);
                return;
            }
            for (size_t j = 0; j < missing_indices.size(); ++j) {
                const size_t idx = missing_indices[j];
                cached_vecs[idx] = std::move(new_vecs[j]);
                if (store && !text_hashes[idx].empty() && !cached_vecs[idx].empty()) {
                    store->put_cached_embedding(text_hashes[idx], model_id, cached_vecs[idx]);
                }
            }
            cb(true, std::move(cached_vecs), "");
        });
}

} // namespace

IngestionService::IngestionService(std::shared_ptr<ModelRegistry> registry,
                                   std::shared_ptr<HnswVectorIndex> index,
                                   std::shared_ptr<storage::SqliteStore> store,
                                   std::string hnsw_path,
                                   size_t chunk_size,
                                   size_t chunk_overlap)
    : registry_(std::move(registry)),
      index_(std::move(index)),
      store_(std::move(store)),
      hnsw_path_(std::move(hnsw_path)),
      splitter_(chunk_size, chunk_overlap),
      coordinator_(registry_) {}

void IngestionService::initialize_index() {
    auto embedder = registry_->embedder();
    const auto active_model = embedder->model_id();
    const int active_dim = embedder->dim();

    auto meta = store_->get_index_metadata();
    if (meta && meta->embed_model == active_model && meta->embed_dim == active_dim) {
        if (index_->load(hnsw_path_, active_dim)) {
            spdlog::info("Loaded HNSW index from {} ({} active vectors)", hnsw_path_, index_->active_count());
            return;
        }
    } else if (meta) {
        spdlog::warn("Embedding model mismatch (stored: {}/{}, active: {}/{}). Re-index required.",
                     meta->embed_model, meta->embed_dim, active_model, active_dim);
    }

    index_->reset(active_dim);
    store_->set_index_metadata(active_model, active_dim);
}

void IngestionService::ingest_document(const std::string& filename,
                                       const std::string& raw_bytes,
                                       std::function<void(IngestResult)> cb,
                                       const std::string& kb_id,
                                       const std::string& source_url) {
    const std::string effective_kb = kb_id.empty() ? "kb_default" : kb_id;
    const std::string content_hash = sha256_hex(raw_bytes);
    if (auto existing = store_->find_document_by_hash(content_hash, effective_kb)) {
        spdlog::info("Deduplicated '{}' in {} -> existing {} ({} chunks)", filename, effective_kb, existing->id, existing->chunk_count);
        cb(IngestResult{true, existing->id, existing->filename, existing->chunk_count, ""});
        return;
    }

    coordinator_.extract(filename, raw_bytes, [this, filename, content_hash, effective_kb, source_url, cb = std::move(cb)](ExtractionResult ext) mutable {
        if (!ext.ok || ext.markdown_text.empty()) {
            cb(IngestResult{false, "", filename, 0, ext.error.empty() ? "Extraction produced empty text" : ext.error});
            return;
        }
        ingest_extracted_markdown(filename, ext.markdown_text, ext.source_type, content_hash, std::move(cb), effective_kb, source_url);
    });
}

void IngestionService::ingest_extracted_markdown(const std::string& filename,
                                                 const std::string& content,
                                                 const std::string& source_type,
                                                 const std::string& content_hash,
                                                 std::function<void(IngestResult)> cb,
                                                 const std::string& kb_id,
                                                 const std::string& source_url) {
    const std::string effective_kb = kb_id.empty() ? "kb_default" : kb_id;
    if (!content_hash.empty()) {
        if (auto existing = store_->find_document_by_hash(content_hash, effective_kb)) {
            spdlog::info("Deduplicated '{}' in {} -> existing {} ({} chunks)", filename, effective_kb, existing->id, existing->chunk_count);
            cb(IngestResult{true, existing->id, existing->filename, existing->chunk_count, ""});
            return;
        }
    }

    auto chunks = splitter_.split(content);
    if (chunks.empty()) {
        cb(IngestResult{false, "", filename, 0, "Document produced 0 non-empty chunks"});
        return;
    }

    auto embedder = registry_->embedder();
    const std::string doc_id = "doc_" + drogon::utils::getUuid().substr(0, 8);

    std::vector<std::string> chunk_texts;
    chunk_texts.reserve(chunks.size());
    for (const auto& c : chunks) {
        chunk_texts.push_back(c.content);
    }

    auto finalize_ingest = [this, doc_id, effective_kb, source_url, filename, content, content_hash, source_type,
                            chunks = std::move(chunks), embedder, cb = std::move(cb)](
                               bool emb_ok, std::vector<std::vector<float>> vectors, std::string err) {
        if (!emb_ok || vectors.size() != chunks.size()) {
            cb(IngestResult{false, "", filename, 0, emb_ok ? "Embedding count mismatch" : err});
            return;
        }
        if (vectors.empty() || vectors[0].empty()) {
            cb(IngestResult{false, "", filename, 0, "Empty embedding vector"});
            return;
        }
        const int vec_dim = static_cast<int>(vectors[0].size());
        if (vec_dim != index_->dim()) {
            index_->reset(vec_dim);
        }
        store_->set_index_metadata(embedder->model_id(), vec_dim);

        storage::DocumentRecord doc;
        doc.id = doc_id;
        doc.kb_id = effective_kb;
        doc.filename = filename;
        doc.content = content;
        doc.chunk_count = static_cast<int>(chunks.size());
        doc.content_hash = content_hash;
        doc.source_type = source_type;
        doc.source_url = source_url;
        if (!store_->insert_document(doc)) {
            cb(IngestResult{false, "", filename, 0, "Failed to persist document in SQLite"});
            return;
        }

        for (size_t i = 0; i < chunks.size(); ++i) {
            uint64_t chunk_id = store_->insert_chunk(doc_id, chunks[i].chunk_index, chunks[i].content);
            if (chunk_id > 0) {
                index_->insert_point(chunk_id, vectors[i]);
            }
        }
        index_->save(hnsw_path_);
        spdlog::info("Ingested '{}' ({}, type={}) with {} chunks", filename, doc_id, source_type, chunks.size());
        cb(IngestResult{true, doc_id, filename, static_cast<int>(chunks.size()), ""});
    };

    resolve_chunk_embeddings(store_, embedder, chunk_texts, std::move(finalize_ingest));
}

bool IngestionService::delete_document(const std::string& doc_id) {
    auto chunk_ids = store_->get_chunk_ids_for_document(doc_id);
    if (!store_->delete_document(doc_id)) return false;
    for (uint64_t cid : chunk_ids) {
        index_->mark_deleted(cid);
    }
    index_->compact_if_needed(0.20);
    index_->save(hnsw_path_);
    return true;
}

bool IngestionService::delete_knowledge_base(const std::string& kb_id) {
    auto chunk_ids = store_->get_chunk_ids_for_kb(kb_id);
    if (!store_->delete_knowledge_base(kb_id)) return false;
    for (uint64_t cid : chunk_ids) {
        index_->mark_deleted(cid);
    }
    if (!chunk_ids.empty()) {
        index_->compact_if_needed(0.20);
        index_->save(hnsw_path_);
    }
    return true;
}

void IngestionService::reindex_all(std::function<void(bool ok, int total_chunks, std::string error)> cb) {
    auto docs = store_->list_all_documents_with_content();
    auto existing_chunks = store_->list_all_chunks();

    std::unordered_map<std::string, size_t> existing_chars_by_doc;
    std::unordered_map<std::string, int> existing_counts_by_doc;
    for (const auto& c : existing_chunks) {
        existing_chars_by_doc[c.doc_id] += c.content.size();
        ++existing_counts_by_doc[c.doc_id];
    }

    int resplit_docs = 0;
    for (const auto& doc : docs) {
        if (doc.content.empty()) continue;
        const size_t prev_chars = existing_chars_by_doc[doc.id];
        const int prev_count = existing_counts_by_doc[doc.id];
        if (prev_count > 0 && doc.content.size() * 2 < prev_chars) {
            spdlog::warn("Skipping re-split for '{}' ({}): stored content ({} bytes) is smaller than existing chunks ({} bytes)",
                         doc.filename, doc.id, doc.content.size(), prev_chars);
            continue;
        }
        auto split_chunks = splitter_.split(doc.content);
        if (split_chunks.empty()) continue;

        std::vector<std::pair<int, std::string>> new_pairs;
        new_pairs.reserve(split_chunks.size());
        for (auto& tc : split_chunks) {
            new_pairs.emplace_back(tc.chunk_index, std::move(tc.content));
        }
        if (store_->replace_document_chunks(doc.id, new_pairs)) {
            ++resplit_docs;
        } else {
            spdlog::warn("Failed to replace chunks during reindex for '{}' ({})", doc.filename, doc.id);
        }
    }

    auto chunks = store_->list_all_chunks();
    auto embedder = registry_->embedder();
    if (chunks.empty()) {
        index_->reset(embedder->dim());
        store_->set_index_metadata(embedder->model_id(), embedder->dim());
        index_->save(hnsw_path_);
        cb(true, 0, "");
        return;
    }

    std::vector<std::string> texts;
    texts.reserve(chunks.size());
    for (const auto& c : chunks) texts.push_back(c.content);

    resolve_chunk_embeddings(
        store_, embedder, texts,
        [this, chunks = std::move(chunks), embedder, resplit_docs, cb = std::move(cb)](
            bool ok, std::vector<std::vector<float>> vectors, std::string err) {
            if (!ok || vectors.size() != chunks.size() || vectors.empty() || vectors[0].empty()) {
                cb(false, 0, ok ? "Re-index embedding count mismatch" : err);
                return;
            }
            const int vec_dim = static_cast<int>(vectors[0].size());
            index_->reset(vec_dim);
            for (size_t i = 0; i < chunks.size(); ++i) {
                index_->insert_point(chunks[i].id, vectors[i]);
            }
            store_->set_index_metadata(embedder->model_id(), vec_dim);
            index_->save(hnsw_path_);
            spdlog::info("Re-indexed {} chunks across {} re-split documents (embed_model={})",
                         chunks.size(), resplit_docs, embedder->model_id());
            cb(true, static_cast<int>(chunks.size()), "");
        });
}

} // namespace rag::services
