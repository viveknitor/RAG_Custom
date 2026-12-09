import { Injectable, inject } from '@angular/core';
import { HttpClient } from '@angular/common/http';
import { Observable } from 'rxjs';

export interface HealthStatus {
  status: string;
  indexed_chunks: number;
  active_vectors: number;
  llm_provider: string;
  llm_model: string;
  embed_model: string;
}

export interface KnowledgeBaseItem {
  id: string;
  name: string;
  description: string;
  topic_focus: string;
  config?: Partial<KBBuildConfig>;
  doc_count: number;
  chunk_count: number;
  created_at: string;
  updated_at: string;
}

export interface DocumentItem {
  id: string;
  kb_id?: string;
  filename: string;
  chunk_count: number;
  source_type?: string;
  source_url?: string;
  created_at: string;
}

export interface DocumentChunkItem {
  id: number;
  chunk_index: number;
  content: string;
}

export interface DocumentDetail extends DocumentItem {
  content: string;
  chunks: DocumentChunkItem[];
}

export interface KnowledgeBaseDetail extends KnowledgeBaseItem {
  overview_md: string;
  documents: DocumentItem[];
}

export interface KBBuildConfig {
  kb_id?: string;
  kb_name: string;
  description?: string;
  source_mode: 'web_research' | 'urls_only' | 'hybrid';
  domain: 'technical' | 'architecture' | 'general' | 'custom';
  depth: 'quick' | 'standard' | 'deep';
  topic_focus: string;
  custom_instructions: string;
  seed_urls: string[];
  include_domains: string[];
  exclude_domains: string[];
  max_sources: number;
  min_relevance_score: number;
  strict_relevance_filter: boolean;
  generate_overview: boolean;
}

export interface KBBudgetPlan {
  kb_id: string;
  kb_name: string;
  max_sources: number;
  web_query_count: number;
  seed_url_count: number;
  subtopics: string[];
  search_queries: string[];
}

export interface KBSourceEvaluation {
  title: string;
  url: string;
  source_type: string;
  chars: number;
  relevance: number;
  quality: string;
  summary: string;
  accepted: boolean;
  is_seed: boolean;
}

export interface KBStreamHandlers {
  onPlan?: (plan: KBBudgetPlan) => void;
  onStep?: (agent: string, detail: string) => void;
  onSourceEvaluated?: (ev: KBSourceEvaluation) => void;
  onSourceIndexed?: (item: { doc_id: string; filename: string; chunk_count: number; url: string }) => void;
  onDone?: (res: { kb_id: string; kb_name: string; indexed_docs: number; total_chunks: number; overview_md: string }) => void;
  onError?: (message: string) => void;
}

export interface IngestionJobStatus {
  job_id: string;
  filename: string;
  status: 'queued' | 'processing' | 'completed' | 'failed';
  doc_id: string;
  chunk_count: number;
  error: string;
}

export interface TracesSummary {
  count: number;
  total_tokens: number;
  fallback_count: number;
  ttft_p50_ms: number;
  ttft_p95_ms: number;
  ttft_p99_ms: number;
  retrieval_p50_ms: number;
  retrieval_p95_ms: number;
}

export interface RetrievedSource {
  chunk_id: number;
  doc_id: string;
  filename: string;
  chunk_index: number;
  score: number;
  content: string;
}

export interface QueryMetrics {
  trace_id: string;
  thread_id: string;
  grade_decision: 'generate' | 'fallback' | string;
  standalone_query?: string;
  retry_attempted?: boolean;
  clarification_hint?: string;
  suggested_queries?: string[];
  embed_latency_ms: number;
  retrieval_latency_ms: number;
  top_score: number;
  mean_score: number;
  ttft_ms: number;
  generation_latency_ms: number;
  prompt_tokens: number;
  completion_tokens: number;
  total_tokens: number;
  llm_model: string;
}

export interface QueryTrace {
  trace_id: string;
  thread_id: string;
  query: string;
  embed_latency_ms: number;
  retrieval_latency_ms: number;
  top_k: number;
  top_score: number;
  mean_score: number;
  retrieved_doc_ids: string;
  grade_decision: string;
  llm_model: string;
  ttft_ms: number;
  generation_latency_ms: number;
  prompt_tokens: number;
  completion_tokens: number;
  total_tokens: number;
  created_at: string;
}

export interface EvalRunSummary {
  run_id: string;
  dataset_name: string;
  llm_model: string;
  embed_model: string;
  top_k: number;
  total_cases: number;
  unanswerable_cases?: number;
  recall_at_k: number;
  precision_at_k: number;
  mrr: number;
  ndcg_at_k: number;
  faithfulness: number;
  relevance: number;
  context_precision: number;
  citation_validity: number;
  abstention_accuracy?: number;
  created_at?: string;
}

export interface EvalCaseResult {
  id: number;
  query: string;
  category: string;
  complexity: string;
  grade_decision: string;
  expected_doc_ids: string[];
  retrieved_doc_ids: string[];
  retrieved_filenames: string[];
  recall_at_k: number;
  precision_at_k: number;
  mrr: number;
  ndcg_at_k: number;
  faithfulness: number;
  relevance: number;
  context_precision: number;
  citation_validity: number;
  reference_answer: string;
  answer: string;
}

export interface EvalCategorySummary {
  category: string;
  count: number;
  answerable_count: number;
  unanswerable_count: number;
  recall_at_k: number;
  precision_at_k: number;
  mrr: number;
  ndcg_at_k: number;
  faithfulness: number;
  relevance: number;
  context_precision: number;
  citation_validity: number;
  abstention_accuracy: number;
}

export interface EvalRunDetail {
  run_id: string;
  dataset_name: string;
  llm_model: string;
  embed_model: string;
  top_k: number;
  total_cases: number;
  unanswerable_cases: number;
  created_at: string;
  summary: {
    recall_at_k: number;
    precision_at_k: number;
    mrr: number;
    ndcg_at_k: number;
    faithfulness: number;
    relevance: number;
    context_precision: number;
    citation_validity: number;
    abstention_accuracy: number;
  };
  category_summary: EvalCategorySummary[];
  results: EvalCaseResult[];
}

export interface StreamHandlers {
  onStep?: (step: string, detail: string) => void;
  onSources?: (sources: RetrievedSource[]) => void;
  onSuggestions?: (hint: string, suggestions: string[]) => void;
  onToken?: (text: string) => void;
  onMetrics?: (metrics: QueryMetrics) => void;
  onDone?: () => void;
  onError?: (message: string) => void;
}

export interface DatasetBuildConfig {
  dataset_name: string;
  source_mode: 'web_search' | 'local_docs' | 'hybrid';
  kb_id?: string;
  doc_ids: string[];
  domain: 'technical' | 'rag_qa' | 'architecture' | 'general' | 'custom';
  complexity: 'basic' | 'intermediate' | 'advanced' | 'mixed';
  detail_level: 'concise' | 'detailed' | 'exhaustive';
  topic_focus: string;
  custom_instructions: string;
  count: number;
  max_web_pages: number;
  include_unanswerable: boolean;
  auto_index_sources: boolean;
}

export interface DataBudgetPlan {
  total_cases: number;
  factual_count: number;
  procedural_count: number;
  multi_hop_count: number;
  unanswerable_count: number;
  web_query_count: number;
  max_web_pages: number;
  search_queries: string[];
}

export interface GoldenDatasetSummary {
  name: string;
  case_count: number;
  file_path: string;
  config: Partial<DatasetBuildConfig>;
  created_at: string;
}

export interface DatasetStreamHandlers {
  onBudget?: (plan: DataBudgetPlan) => void;
  onStep?: (agent: string, detail: string) => void;
  onSource?: (title: string, url: string, chars: number) => void;
  onCandidate?: (item: { query: string; category: string; complexity: string; groundedness: number; verified: boolean }) => void;
  onDone?: (res: { dataset_name: string; file_path: string; total_cases: number }) => void;
  onError?: (message: string) => void;
}

@Injectable({ providedIn: 'root' })
export class RagApiService {
  private http = inject(HttpClient);
  private readonly baseUrl = '/api/v1';

  getHealth(): Observable<HealthStatus> {
    return this.http.get<HealthStatus>(`${this.baseUrl}/health`);
  }

  getModels(): Observable<{ llm_provider: string; llm_model: string; embed_model: string }> {
    return this.http.get<{ llm_provider: string; llm_model: string; embed_model: string }>(`${this.baseUrl}/models`);
  }

  updateModels(payload: { llm_provider?: string; llm_model?: string; embed_model?: string }): Observable<any> {
    return this.http.put(`${this.baseUrl}/models`, payload);
  }

  listKnowledgeBases(): Observable<KnowledgeBaseItem[]> {
    return this.http.get<KnowledgeBaseItem[]>(`${this.baseUrl}/kbs`);
  }

  createKnowledgeBase(payload: { name: string; description?: string; topic_focus?: string }): Observable<KnowledgeBaseItem> {
    return this.http.post<KnowledgeBaseItem>(`${this.baseUrl}/kbs`, payload);
  }

  getKnowledgeBase(kbId: string): Observable<KnowledgeBaseDetail> {
    return this.http.get<KnowledgeBaseDetail>(`${this.baseUrl}/kbs/${encodeURIComponent(kbId)}`);
  }

  deleteKnowledgeBase(kbId: string): Observable<{ deleted: string }> {
    return this.http.delete<{ deleted: string }>(`${this.baseUrl}/kbs/${encodeURIComponent(kbId)}`);
  }

  listDocuments(kbId = ''): Observable<DocumentItem[]> {
    const qs = kbId ? `?kb_id=${encodeURIComponent(kbId)}` : '';
    return this.http.get<DocumentItem[]>(`${this.baseUrl}/documents${qs}`);
  }

  getDocument(id: string): Observable<DocumentDetail> {
    return this.http.get<DocumentDetail>(`${this.baseUrl}/documents/${encodeURIComponent(id)}`);
  }

  uploadDocument(file: File, kbId = 'kb_default'): Observable<{ id: string; kb_id?: string; filename: string; chunk_count: number }> {
    const formData = new FormData();
    formData.append('file', file);
    return this.http.post<{ id: string; kb_id?: string; filename: string; chunk_count: number }>(
      `${this.baseUrl}/documents/upload?kb_id=${encodeURIComponent(kbId)}`,
      formData
    );
  }

  uploadDocumentAsync(file: File, kbId = 'kb_default'): Observable<{ job_id: string; kb_id?: string; status: string }> {
    const formData = new FormData();
    formData.append('file', file);
    return this.http.post<{ job_id: string; kb_id?: string; status: string }>(
      `${this.baseUrl}/documents/upload?async=true&kb_id=${encodeURIComponent(kbId)}`,
      formData
    );
  }

  getJobStatus(jobId: string): Observable<IngestionJobStatus> {
    return this.http.get<IngestionJobStatus>(`${this.baseUrl}/jobs/${encodeURIComponent(jobId)}`);
  }

  deleteDocument(id: string): Observable<{ deleted: string }> {
    return this.http.delete<{ deleted: string }>(`${this.baseUrl}/documents/${encodeURIComponent(id)}`);
  }

  reindexDocuments(): Observable<{ status: string; total_chunks: number }> {
    return this.http.post<{ status: string; total_chunks: number }>(`${this.baseUrl}/documents/reindex`, {});
  }

  listTraces(limit = 50): Observable<QueryTrace[]> {
    return this.http.get<QueryTrace[]>(`${this.baseUrl}/traces?limit=${limit}`);
  }

  getTracesSummary(): Observable<TracesSummary> {
    return this.http.get<TracesSummary>(`${this.baseUrl}/traces/summary`);
  }

  listEvalRuns(): Observable<EvalRunSummary[]> {
    return this.http.get<EvalRunSummary[]>(`${this.baseUrl}/evals/runs`);
  }

  getEvalRun(runId: string): Observable<EvalRunDetail> {
    return this.http.get<EvalRunDetail>(`${this.baseUrl}/evals/runs/${encodeURIComponent(runId)}`);
  }

  runEval(datasetName = 'default', topK = 4): Observable<EvalRunDetail> {
    return this.http.post<EvalRunDetail>(`${this.baseUrl}/evals/run`, { dataset_name: datasetName, top_k: topK });
  }

  listDatasets(): Observable<GoldenDatasetSummary[]> {
    return this.http.get<GoldenDatasetSummary[]>(`${this.baseUrl}/datasets`);
  }

  getDataset(name: string): Observable<any[]> {
    return this.http.get<any[]>(`${this.baseUrl}/datasets/${encodeURIComponent(name)}`);
  }

  private async readSseStream(
    url: string,
    body: unknown,
    onEvent: (eventName: string, data: any) => void,
    onError?: (message: string) => void
  ): Promise<void> {
    const response = await fetch(url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    });

    if (!response.ok || !response.body) {
      onError?.(`Request failed (${response.status})`);
      return;
    }

    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      const frames = buffer.split('\n\n');
      buffer = frames.pop() ?? '';

      for (const frame of frames) {
        if (!frame.trim()) continue;
        let eventName = 'message';
        let dataLine = '';
        for (const line of frame.split('\n')) {
          if (line.startsWith('event:')) {
            eventName = line.slice(6).trim();
          } else if (line.startsWith('data:')) {
            dataLine += line.slice(5).trim();
          }
        }
        if (!dataLine) continue;
        try {
          onEvent(eventName, JSON.parse(dataLine));
        } catch {
          // ignore malformed frame
        }
      }
    }
  }

  async streamQuery(
    query: string,
    threadId: string,
    topK: number,
    handlers: StreamHandlers,
    kbId = ''
  ): Promise<void> {
    await this.readSseStream(
      `${this.baseUrl}/query/stream`,
      { query, thread_id: threadId, top_k: topK, kb_id: kbId },
      (eventName, parsed) => {
        if (eventName === 'state_step') handlers.onStep?.(parsed.step, parsed.detail);
        else if (eventName === 'sources') handlers.onSources?.(parsed.sources ?? []);
        else if (eventName === 'suggestions') handlers.onSuggestions?.(parsed.hint ?? '', parsed.suggestions ?? []);
        else if (eventName === 'token') handlers.onToken?.(parsed.text ?? '');
        else if (eventName === 'metrics') handlers.onMetrics?.(parsed);
        else if (eventName === 'done') handlers.onDone?.();
        else if (eventName === 'error') handlers.onError?.(parsed.message ?? 'Stream error');
      },
      handlers.onError
    );
  }

  async buildKnowledgeBaseStream(config: KBBuildConfig, handlers: KBStreamHandlers): Promise<void> {
    const url = config.kb_id
      ? `${this.baseUrl}/kbs/${encodeURIComponent(config.kb_id)}/build`
      : `${this.baseUrl}/kbs/build`;
    await this.readSseStream(
      url,
      config,
      (eventName, parsed) => {
        if (eventName === 'kb_plan') handlers.onPlan?.(parsed);
        else if (eventName === 'agent_step') handlers.onStep?.(parsed.agent, parsed.detail);
        else if (eventName === 'source_evaluated') handlers.onSourceEvaluated?.(parsed);
        else if (eventName === 'source_indexed') handlers.onSourceIndexed?.(parsed);
        else if (eventName === 'done') handlers.onDone?.(parsed);
        else if (eventName === 'error') handlers.onError?.(parsed.message ?? 'Knowledge base build failed');
      },
      handlers.onError
    );
  }

  async generateDatasetStream(config: DatasetBuildConfig, handlers: DatasetStreamHandlers): Promise<void> {
    await this.readSseStream(
      `${this.baseUrl}/datasets/generate`,
      config,
      (eventName, parsed) => {
        if (eventName === 'budget_plan') handlers.onBudget?.(parsed);
        else if (eventName === 'agent_step') handlers.onStep?.(parsed.agent, parsed.detail);
        else if (eventName === 'source_gathered') handlers.onSource?.(parsed.title, parsed.url, parsed.chars);
        else if (eventName === 'candidate') handlers.onCandidate?.(parsed);
        else if (eventName === 'done') handlers.onDone?.(parsed);
        else if (eventName === 'error') handlers.onError?.(parsed.message ?? 'Dataset generation failed');
      },
      handlers.onError
    );
  }
}
