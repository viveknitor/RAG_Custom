import { Component, OnInit, computed, inject, signal } from '@angular/core';
import { CommonModule } from '@angular/common';
import { FormsModule } from '@angular/forms';
import {
  DataBudgetPlan,
  DatasetBuildConfig,
  EvalCaseResult,
  EvalRunDetail,
  EvalRunSummary,
  GoldenDatasetSummary,
  KnowledgeBaseItem,
  QueryTrace,
  RagApiService,
  TracesSummary,
} from '../../core/services/rag-api.service';
import { renderMarkdown } from '../../core/utils/markdown';

interface IndexedEvalCase {
  idx: number;
  item: EvalCaseResult;
  attention: boolean;
}

@Component({
  selector: 'app-observability-dashboard',
  standalone: true,
  imports: [CommonModule, FormsModule],
  template: `
    <div class="page">
      <header class="page-header">
        <div>
          <h1>Observability &amp; Evaluations</h1>
          <p class="subtitle">Run evaluations against Knowledge Bases, synthesize KB test suites, and inspect query traces.</p>
        </div>
        <div class="header-actions">
          <select class="dataset-select" [(ngModel)]="selectedDataset" [disabled]="runningEval()">
            @for (ds of datasets(); track ds.name) {
              <option [value]="ds.name">{{ ds.name }} ({{ ds.case_count }} cases)</option>
            }
          </select>
          <button type="button" class="btn" (click)="refresh()" [disabled]="runningEval() || buildingDataset()">Refresh</button>
          <button type="button" class="btn btn-primary" (click)="triggerEval()" [disabled]="runningEval() || buildingDataset()">
            {{ runningEval() ? 'Running evaluation...' : 'Run evaluation' }}
          </button>
        </div>
      </header>

      @if (evalError()) {
        <div class="error-banner">{{ evalError() }}</div>
      }

      <section class="section builder-card">
        <div class="section-head">
          <div>
            <h2>Eval Suite Generator (From Knowledge Base)</h2>
            <p class="hint">Synthesize grounded Q&amp;A benchmark cases strictly from an existing Knowledge Base.</p>
          </div>
          <button type="button" class="btn btn-primary" (click)="generateDataset()" [disabled]="buildingDataset() || !buildConfig.kb_id">
            {{ buildingDataset() ? 'Generating eval suite...' : 'Generate eval suite' }}
          </button>
        </div>

        <div class="builder-grid">
          <label class="field">
            <span>Target Knowledge Base</span>
            <select [(ngModel)]="buildConfig.kb_id" [disabled]="buildingDataset()">
              @for (kb of knowledgeBases(); track kb.id) {
                <option [value]="kb.id">{{ kb.name }} ({{ kb.doc_count }} docs)</option>
              }
            </select>
          </label>

          <label class="field">
            <span>Eval Suite Name</span>
            <input type="text" [(ngModel)]="buildConfig.dataset_name" [disabled]="buildingDataset()" placeholder="e.g. kb_rag_eval" />
          </label>

          <label class="field">
            <span>Domain / Style</span>
            <select [(ngModel)]="buildConfig.domain" [disabled]="buildingDataset()">
              <option value="technical">Technical / Engineering</option>
              <option value="rag_qa">RAG Grounding &amp; Citations</option>
              <option value="architecture">System Architecture</option>
              <option value="general">General Comprehension</option>
              <option value="custom">Custom Instructions</option>
            </select>
          </label>

          <label class="field">
            <span>Complexity</span>
            <select [(ngModel)]="buildConfig.complexity" [disabled]="buildingDataset()">
              <option value="mixed">Mixed (Balanced)</option>
              <option value="basic">Basic (Single-hop Factual)</option>
              <option value="intermediate">Intermediate (Procedural)</option>
              <option value="advanced">Advanced (Multi-hop)</option>
            </select>
          </label>

          <label class="field">
            <span>Detail Level</span>
            <select [(ngModel)]="buildConfig.detail_level" [disabled]="buildingDataset()">
              <option value="concise">Concise</option>
              <option value="detailed">Detailed</option>
              <option value="exhaustive">Exhaustive</option>
            </select>
          </label>

          <label class="field">
            <span>Total Cases (1–50)</span>
            <input type="number" min="1" max="50" [(ngModel)]="buildConfig.count" [disabled]="buildingDataset()" />
          </label>

          <label class="field field-wide">
            <span>Topic Focus (optional)</span>
            <input
              type="text"
              [(ngModel)]="buildConfig.topic_focus"
              [disabled]="buildingDataset()"
              placeholder="Optional focus filter within the selected Knowledge Base"
            />
          </label>

          @if (buildConfig.domain === 'custom' || buildConfig.custom_instructions) {
            <label class="field field-wide">
              <span>Custom Instructions</span>
              <input
                type="text"
                [(ngModel)]="buildConfig.custom_instructions"
                [disabled]="buildingDataset()"
                placeholder="Optional constraints, persona, or question style"
              />
            </label>
          }

          <div class="field-checks field-wide">
            <label class="check-item">
              <input type="checkbox" [(ngModel)]="buildConfig.include_unanswerable" [disabled]="buildingDataset()" />
              <span>Include adversarial unanswerable cases (tests abstention)</span>
            </label>
          </div>
        </div>

        @if (buildError()) {
          <div class="error-banner" style="margin-top: 12px">{{ buildError() }}</div>
        }
        @if (buildDoneMsg()) {
          <div class="success-banner mono">{{ buildDoneMsg() }}</div>
        }

        @if (budgetPlan(); as bp) {
          <div class="budget-strip mono">
            <span>Plan: {{ bp.total_cases }} cases</span>
            <span>Factual {{ bp.factual_count }}</span>
            <span>Procedural {{ bp.procedural_count }}</span>
            <span>Multi-hop {{ bp.multi_hop_count }}</span>
            <span>Unanswerable {{ bp.unanswerable_count }}</span>
            @if (bp.web_query_count > 0) {
              <span>Web: {{ bp.web_query_count }} queries / max {{ bp.max_web_pages }} pages</span>
            }
          </div>
        }

        @if (agentLogs().length > 0) {
          <div class="agent-log">
            @for (log of agentLogs(); track $index) {
              <div class="log-row mono">
                <span class="log-agent">[{{ log.agent }}]</span>
                <span>{{ log.detail }}</span>
              </div>
            }
          </div>
        }
      </section>

      <section class="section">
        <div class="section-head" style="margin-bottom: 12px;">
          <div>
            <h2>Evaluation Runs</h2>
            <p class="hint">Select any run to inspect per-query retrieval metrics, LLM judge scores, expected vs. retrieved sources, and answers.</p>
          </div>
        </div>
        @if (evalRuns().length === 0) {
          <p class="empty-hint">No evaluation runs recorded yet. Click "Run evaluation" to score the selected dataset.</p>
        } @else {
          <div class="table-wrap">
            <table class="data-table">
              <thead>
                <tr>
                  <th>Run ID</th>
                  <th>Dataset</th>
                  <th>LLM Model</th>
                  <th>Cases</th>
                  <th>Recall@K</th>
                  <th>Precision@K</th>
                  <th>MRR</th>
                  <th>nDCG@K</th>
                  <th>Faithfulness</th>
                  <th>Relevance</th>
                  <th>Ctx Prec</th>
                  <th>Citations</th>
                  <th>Abstention</th>
                  <th></th>
                </tr>
              </thead>
              <tbody>
                @for (r of evalRuns(); track r.run_id) {
                  <tr
                    class="clickable-row"
                    [class.active-row]="selectedRun()?.run_id === r.run_id"
                    (click)="selectRun(r.run_id)"
                  >
                    <td class="mono">{{ r.run_id }}</td>
                    <td class="mono">{{ r.dataset_name }}</td>
                    <td class="mono">{{ r.llm_model }}</td>
                    <td class="mono tabular">{{ r.total_cases }}</td>
                    <td class="mono tabular">{{ formatPct(r.recall_at_k) }}</td>
                    <td class="mono tabular">{{ formatPct(r.precision_at_k) }}</td>
                    <td class="mono tabular">{{ r.mrr.toFixed(3) }}</td>
                    <td class="mono tabular">{{ r.ndcg_at_k.toFixed(3) }}</td>
                    <td class="mono tabular" [class.good]="r.faithfulness >= 0.7">{{ formatPct(r.faithfulness) }}</td>
                    <td class="mono tabular" [class.good]="r.relevance >= 0.7">{{ formatPct(r.relevance) }}</td>
                    <td class="mono tabular">{{ formatPct(r.context_precision) }}</td>
                    <td class="mono tabular">{{ formatPct(r.citation_validity) }}</td>
                    <td class="mono tabular muted">
                      {{ r.abstention_accuracy !== undefined && r.abstention_accuracy >= 0 ? formatPct(r.abstention_accuracy) : '—' }}
                    </td>
                    <td class="action-cell" (click)="$event.stopPropagation()">
                      <button
                        type="button"
                        class="btn btn-sm"
                        [class.btn-primary]="selectedRun()?.run_id === r.run_id"
                        (click)="selectRun(r.run_id)"
                        [disabled]="loadingRunDetail()"
                      >
                        {{ selectedRun()?.run_id === r.run_id ? 'Inspecting' : 'Inspect' }}
                      </button>
                    </td>
                  </tr>
                }
              </tbody>
            </table>
          </div>
        }
      </section>

      @if (loadingRunDetail()) {
        <section class="section detail-card">
          <p class="hint">Loading per-query evaluation results...</p>
        </section>
      } @else if (runDetailError()) {
        <div class="error-banner">{{ runDetailError() }}</div>
      } @else if (selectedRun(); as run) {
        <section class="section detail-card" aria-label="Per-query evaluation breakdown">
          <div class="section-head">
            <div>
              <h2>Per-Query Evaluation Breakdown</h2>
              <div class="run-meta mono">
                <span>{{ run.run_id }}</span>
                <span>Dataset: {{ run.dataset_name }}</span>
                <span>LLM: {{ run.llm_model }}</span>
                <span>Embed: {{ run.embed_model }}</span>
                <span>Top-K: {{ run.top_k }}</span>
                <span>{{ run.total_cases }} queries</span>
                @if (run.created_at) {
                  <span>{{ run.created_at }}</span>
                }
              </div>
            </div>
            <div class="detail-actions">
              <button type="button" class="btn btn-sm" (click)="expandAllVisible()" [disabled]="filteredCases().length === 0">
                Expand visible
              </button>
              <button type="button" class="btn btn-sm" (click)="collapseAll()" [disabled]="!hasExpandedCases()">
                Collapse all
              </button>
              <button type="button" class="btn btn-sm" (click)="closeRunDetail()">Close</button>
            </div>
          </div>

          <div class="summary-strip mono">
            <span>Recall@K: {{ formatPct(run.summary.recall_at_k) }}</span>
            <span>Precision@K: {{ formatPct(run.summary.precision_at_k) }}</span>
            <span>MRR: {{ run.summary.mrr.toFixed(3) }}</span>
            <span>nDCG@K: {{ run.summary.ndcg_at_k.toFixed(3) }}</span>
            <span>Faithfulness: {{ formatPct(run.summary.faithfulness) }}</span>
            <span>Relevance: {{ formatPct(run.summary.relevance) }}</span>
            <span>Ctx Precision: {{ formatPct(run.summary.context_precision) }}</span>
            <span>Citations: {{ formatPct(run.summary.citation_validity) }}</span>
            @if (run.unanswerable_cases > 0 && run.summary.abstention_accuracy >= 0) {
              <span>Abstention ({{ run.unanswerable_cases }}): {{ formatPct(run.summary.abstention_accuracy) }}</span>
            }
          </div>

          @if (run.category_summary.length > 0) {
            <div class="category-bar" role="tablist" aria-label="Filter by question category">
              <button
                type="button"
                class="cat-pill"
                [class.active]="selectedCategory() === 'all'"
                (click)="selectedCategory.set('all')"
              >
                <span>All</span>
                <span class="mono">{{ run.results.length }}</span>
              </button>
              @for (cat of run.category_summary; track cat.category) {
                <button
                  type="button"
                  class="cat-pill"
                  [class.active]="selectedCategory() === cat.category"
                  (click)="selectedCategory.set(cat.category)"
                >
                  <span>{{ formatCategory(cat.category) }} ({{ cat.count }})</span>
                  <span class="cat-metric mono">
                    @if (cat.category === 'unanswerable' && cat.abstention_accuracy >= 0) {
                      Abst. {{ formatPct(cat.abstention_accuracy) }}
                    } @else {
                      Rel {{ formatPct(cat.relevance) }} · Rec {{ formatPct(cat.recall_at_k) }}
                    }
                  </span>
                </button>
              }
            </div>
          }

          <div class="filter-bar">
            <div class="tab-group" role="group" aria-label="Filter by score status">
              <button
                type="button"
                class="tab-btn"
                [class.active]="statusFilter() === 'all'"
                (click)="statusFilter.set('all')"
              >
                All ({{ categoryScopedCount() }})
              </button>
              <button
                type="button"
                class="tab-btn"
                [class.active]="statusFilter() === 'attention'"
                (click)="statusFilter.set('attention')"
              >
                Needs attention ({{ attentionCount() }})
              </button>
              <button
                type="button"
                class="tab-btn"
                [class.active]="statusFilter() === 'passing'"
                (click)="statusFilter.set('passing')"
              >
                Passing ({{ passingCount() }})
              </button>
            </div>
            <input
              type="search"
              class="search-input"
              [ngModel]="querySearch()"
              (ngModelChange)="querySearch.set($event)"
              placeholder="Search query, source filename, or answer..."
              aria-label="Filter evaluation cases"
            />
          </div>

          @if (filteredCases().length === 0) {
            <p class="empty-hint">No queries match the active category or status filter.</p>
          } @else {
            <div class="table-wrap">
              <table class="data-table cases-table">
                <thead>
                  <tr>
                    <th>#</th>
                    <th>Query</th>
                    <th>Category</th>
                    <th>Decision</th>
                    <th>Recall@K</th>
                    <th>Prec@K</th>
                    <th>MRR</th>
                    <th>nDCG@K</th>
                    <th>Faith</th>
                    <th>Rel</th>
                    <th>Ctx Prec</th>
                    <th>Cit</th>
                    <th></th>
                  </tr>
                </thead>
                <tbody>
                  @for (entry of filteredCases(); track entry.idx) {
                    <tr
                      class="clickable-row"
                      [class.attention-row]="entry.attention"
                      [class.expanded-parent]="isExpanded(entry.idx)"
                      (click)="toggleCase(entry.idx)"
                    >
                      <td class="mono tabular muted">{{ entry.idx + 1 }}</td>
                      <td class="case-query-cell" [title]="entry.item.query">{{ entry.item.query }}</td>
                      <td>
                        <span class="cat-badge mono">{{ formatCategory(entry.item.category) }}</span>
                      </td>
                      <td>
                        @if (entry.item.grade_decision) {
                          <span
                            class="badge mono"
                            [class.fallback]="entry.item.grade_decision !== 'generate'"
                          >
                            {{ entry.item.grade_decision }}
                          </span>
                        } @else {
                          <span class="mono muted">—</span>
                        }
                      </td>
                      @if (isUnanswerable(entry.item)) {
                        <td class="mono tabular muted" title="Unanswerable case (no expected documents)">—</td>
                        <td class="mono tabular muted" title="Unanswerable case (no expected documents)">—</td>
                        <td class="mono tabular muted" title="Unanswerable case (no expected documents)">—</td>
                        <td class="mono tabular muted" title="Unanswerable case (no expected documents)">—</td>
                      } @else {
                        <td class="mono tabular" [class.good]="entry.item.recall_at_k >= 0.7" [class.warn]="entry.item.recall_at_k < 0.7">
                          {{ formatPct(entry.item.recall_at_k) }}
                        </td>
                        <td class="mono tabular">{{ formatPct(entry.item.precision_at_k) }}</td>
                        <td class="mono tabular">{{ entry.item.mrr.toFixed(3) }}</td>
                        <td class="mono tabular">{{ entry.item.ndcg_at_k.toFixed(3) }}</td>
                      }
                      <td class="mono tabular" [class.good]="entry.item.faithfulness >= 0.7" [class.warn]="entry.item.faithfulness < 0.7">
                        {{ formatPct(entry.item.faithfulness) }}
                      </td>
                      <td class="mono tabular" [class.good]="entry.item.relevance >= 0.7" [class.warn]="entry.item.relevance < 0.7">
                        {{ formatPct(entry.item.relevance) }}
                      </td>
                      <td class="mono tabular">{{ formatPct(entry.item.context_precision) }}</td>
                      <td class="mono tabular" [class.warn]="entry.item.citation_validity < 0.7">
                        {{ formatPct(entry.item.citation_validity) }}
                      </td>
                      <td class="action-cell" (click)="$event.stopPropagation()">
                        <button type="button" class="btn btn-sm" (click)="toggleCase(entry.idx)">
                          {{ isExpanded(entry.idx) ? 'Hide' : 'Details' }}
                        </button>
                      </td>
                    </tr>

                    @if (isExpanded(entry.idx)) {
                      <tr class="case-detail-row">
                        <td colspan="13">
                          <div class="case-inspector">
                            <div class="case-meta-row">
                              <span class="mono muted">Query #{{ entry.idx + 1 }}</span>
                              @if (entry.item.complexity) {
                                <span class="cat-badge mono">Complexity: {{ entry.item.complexity }}</span>
                              }
                              @if (entry.attention) {
                                <span class="badge fallback mono">Needs attention</span>
                              } @else {
                                <span class="badge mono">Passing</span>
                              }
                            </div>

                            <div class="full-query-box">{{ entry.item.query }}</div>

                            <div class="sources-compare">
                              <div class="source-group">
                                <div class="panel-label">Expected Sources</div>
                                <div class="chip-list">
                                  @if (entry.item.expected_doc_ids.length === 0) {
                                    <span class="chip chip-neutral mono">None (unanswerable case)</span>
                                  } @else {
                                    @for (exp of entry.item.expected_doc_ids; track $index) {
                                      <span
                                        class="chip mono"
                                        [class.chip-hit]="isExpectedHit(entry.item, exp)"
                                        [class.chip-miss]="!isExpectedHit(entry.item, exp)"
                                      >
                                        {{ exp }}
                                      </span>
                                    }
                                  }
                                </div>
                              </div>

                              <div class="source-group">
                                <div class="panel-label">Retrieved Sources (Top-{{ run.top_k }})</div>
                                <div class="chip-list">
                                  @if (retrievedDisplayList(entry.item).length === 0) {
                                    <span class="chip chip-neutral mono">No sources retrieved</span>
                                  } @else {
                                    @for (src of retrievedDisplayList(entry.item); track $index) {
                                      <span
                                        class="chip mono"
                                        [class.chip-hit]="isRetrievedHit(entry.item, $index)"
                                        [class.chip-neutral]="!isRetrievedHit(entry.item, $index)"
                                      >
                                        #{{ $index + 1 }} {{ src }}
                                      </span>
                                    }
                                  }
                                </div>
                              </div>
                            </div>

                            <div class="answers-compare">
                              <div class="answer-pane">
                                <div class="panel-label">Reference Answer</div>
                                @if (entry.item.reference_answer) {
                                  <div class="answer-body md-body" [innerHTML]="formatMarkdown(entry.item.reference_answer)"></div>
                                } @else {
                                  <p class="muted" style="font-size: 13px;">Reference answer was not persisted for this legacy run.</p>
                                }
                              </div>
                              <div class="answer-pane">
                                <div class="panel-label">Generated Answer</div>
                                @if (entry.item.answer) {
                                  <div class="answer-body md-body" [innerHTML]="formatMarkdown(entry.item.answer)"></div>
                                } @else {
                                  <p class="muted" style="font-size: 13px;">No generated answer recorded.</p>
                                }
                              </div>
                            </div>
                          </div>
                        </td>
                      </tr>
                    }
                  }
                </tbody>
              </table>
            </div>
          }
        </section>
      }

      <section class="section">
        <h2>Recent Query Traces</h2>
        @if (tracesSummary(); as ts) {
          @if (ts.count > 0) {
            <div class="budget-strip mono" style="margin-top: 0; margin-bottom: 12px;">
              <span>Queries: {{ ts.count }}</span>
              <span>TTFT p50: {{ ts.ttft_p50_ms.toFixed(0) }}ms</span>
              <span>TTFT p95: {{ ts.ttft_p95_ms.toFixed(0) }}ms</span>
              <span>TTFT p99: {{ ts.ttft_p99_ms.toFixed(0) }}ms</span>
              <span>Retrieval p95: {{ ts.retrieval_p95_ms.toFixed(2) }}ms</span>
              <span>Tokens: {{ ts.total_tokens }}</span>
            </div>
          }
        }
        @if (traces().length === 0) {
          <p class="empty-hint">No query traces recorded yet.</p>
        } @else {
          <div class="table-wrap">
            <table class="data-table">
              <thead>
                <tr>
                  <th>Query</th>
                  <th>Decision</th>
                  <th>Top Score</th>
                  <th>Embed</th>
                  <th>HNSW</th>
                  <th>TTFT</th>
                  <th>Tokens</th>
                  <th>Model</th>
                </tr>
              </thead>
              <tbody>
                @for (t of traces(); track t.trace_id) {
                  <tr>
                    <td class="query-cell">{{ t.query }}</td>
                    <td>
                      <span class="badge mono" [class.fallback]="t.grade_decision !== 'generate'">
                        {{ t.grade_decision }}
                      </span>
                    </td>
                    <td class="mono tabular">{{ t.top_score.toFixed(3) }}</td>
                    <td class="mono tabular">{{ t.embed_latency_ms.toFixed(0) }}ms</td>
                    <td class="mono tabular">{{ t.retrieval_latency_ms.toFixed(2) }}ms</td>
                    <td class="mono tabular">{{ t.ttft_ms.toFixed(0) }}ms</td>
                    <td class="mono tabular">{{ t.total_tokens }}</td>
                    <td class="mono muted">{{ t.llm_model }}</td>
                  </tr>
                }
              </tbody>
            </table>
          </div>
        }
      </section>
    </div>
  `,
  styles: [`
    .page {
      padding: 24px 32px;
      max-width: 1340px;
    }
    .page-header {
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: flex-end;
      gap: 16px;
      padding-bottom: 18px;
      border-bottom: 1px solid var(--rule);
      margin-bottom: 24px;
    }
    .page-header h1 {
      font-size: 18px;
    }
    .subtitle {
      font-size: 13px;
      color: var(--muted);
      margin-top: 2px;
    }
    .header-actions {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 10px;
    }
    .dataset-select {
      padding: 7px 10px;
      border: 1px solid var(--rule);
      border-radius: 4px;
      background: var(--surface);
      color: var(--ink);
      font-size: 13px;
    }
    .section.builder-card {
      margin-bottom: 28px;
    }
    .section-head {
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 12px;
      margin-bottom: 16px;
    }
    .section-head h2 {
      margin-bottom: 2px;
    }
    .hint {
      font-size: 13px;
      color: var(--muted);
    }
    .budget-strip {
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
      margin-top: 14px;
      padding: 8px 12px;
      background: var(--cobalt-soft);
      border: 1px solid #BFDBFE;
      border-radius: 4px;
      font-size: 12px;
      color: var(--cobalt);
    }
    .success-banner {
      margin-top: 12px;
      padding: 8px 12px;
      background: var(--verdigris-soft);
      border: 1px solid #99F6E4;
      color: var(--verdigris);
      border-radius: 4px;
      font-size: 12px;
    }
    .error-banner {
      padding: 10px 14px;
      margin-bottom: 18px;
      background: #FEF2F2;
      border: 1px solid #FECACA;
      color: #991B1B;
      border-radius: 4px;
      font-size: 13px;
    }
    .section {
      margin-bottom: 28px;
    }
    .section h2 {
      font-size: 15px;
      margin-bottom: 12px;
    }
    .empty-hint {
      font-size: 14px;
      color: var(--muted);
      padding: 18px;
      background: var(--surface);
      border: 1px solid var(--rule);
      border-radius: 4px;
    }
    .data-table {
      font-size: 13px;
    }
    .data-table th, .data-table td {
      padding: 10px 12px;
    }
    .query-cell {
      max-width: 300px;
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
    }
    .good {
      color: var(--verdigris);
      font-weight: 500;
    }
    .warn {
      color: var(--amber);
      font-weight: 500;
    }
    .muted {
      color: var(--muted);
    }
    .clickable-row {
      cursor: pointer;
    }
    .clickable-row:hover td {
      background: var(--paper);
    }
    .active-row td,
    .active-row:hover td {
      background: var(--cobalt-soft);
    }
    .attention-row td:first-child {
      border-left: 3px solid var(--amber);
    }
    .expanded-parent td {
      background: var(--paper);
    }
    .action-cell {
      white-space: nowrap;
      text-align: right;
    }
    .detail-card {
      background: var(--surface);
      border: 1px solid var(--rule);
      border-radius: 6px;
      padding: 18px 20px;
    }
    .run-meta {
      display: flex;
      flex-wrap: wrap;
      gap: 10px 14px;
      font-size: 12px;
      color: var(--muted);
      margin-top: 4px;
    }
    .detail-actions {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      align-items: center;
    }
    .filter-bar {
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 10px;
      margin-bottom: 12px;
    }
    .search-input {
      min-width: 260px;
      flex: 1 1 280px;
      max-width: 420px;
      padding: 6px 10px;
      border: 1px solid var(--rule);
      border-radius: 4px;
      background: var(--paper);
      color: var(--ink);
      font-size: 13px;
    }
    .cases-table th,
    .cases-table td {
      padding: 9px 10px;
    }
    .case-query-cell {
      max-width: 340px;
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
    }
    .badge {
      padding: 2px 7px;
      border-radius: 3px;
      font-size: 12px;
      background: var(--verdigris-soft);
      color: var(--verdigris);
      border: 1px solid #99F6E4;
    }
    .badge.fallback {
      background: var(--amber-soft);
      color: var(--amber);
      border-color: #FDE68A;
    }
  `]
})
export class ObservabilityDashboardComponent implements OnInit {
  private api = inject(RagApiService);

  evalRuns = signal<EvalRunSummary[]>([]);
  selectedRun = signal<EvalRunDetail | null>(null);
  loadingRunDetail = signal(false);
  runDetailError = signal('');
  private userClosedDetail = false;
  selectedCategory = signal<string>('all');
  statusFilter = signal<'all' | 'attention' | 'passing'>('all');
  querySearch = signal('');
  expandedCases = signal<Record<number, boolean>>({});

  traces = signal<QueryTrace[]>([]);
  tracesSummary = signal<TracesSummary | null>(null);
  datasets = signal<GoldenDatasetSummary[]>([]);
  knowledgeBases = signal<KnowledgeBaseItem[]>([]);
  runningEval = signal(false);
  evalError = signal('');

  buildingDataset = signal(false);
  buildError = signal('');
  buildDoneMsg = signal('');
  budgetPlan = signal<DataBudgetPlan | null>(null);
  agentLogs = signal<{ agent: string; detail: string }[]>([]);

  selectedDataset = 'default';
  buildConfig: DatasetBuildConfig = {
    dataset_name: 'kb_rag_eval',
    source_mode: 'local_docs',
    kb_id: 'kb_default',
    doc_ids: [],
    domain: 'technical',
    complexity: 'mixed',
    detail_level: 'detailed',
    topic_focus: '',
    custom_instructions: '',
    count: 8,
    max_web_pages: 0,
    include_unanswerable: true,
    auto_index_sources: false,
  };

  private categoryScopedCases = computed<IndexedEvalCase[]>(() => {
    const run = this.selectedRun();
    if (!run) return [];
    const cat = this.selectedCategory();
    return run.results
      .map((item, idx) => ({ item, idx, attention: this.needsAttention(item) }))
      .filter((entry) => cat === 'all' || entry.item.category === cat);
  });

  categoryScopedCount = computed(() => this.categoryScopedCases().length);
  attentionCount = computed(() => this.categoryScopedCases().filter((e) => e.attention).length);
  passingCount = computed(() => this.categoryScopedCases().filter((e) => !e.attention).length);

  filteredCases = computed<IndexedEvalCase[]>(() => {
    const status = this.statusFilter();
    const q = this.querySearch().trim().toLowerCase();
    return this.categoryScopedCases().filter((entry) => {
      if (status === 'attention' && !entry.attention) return false;
      if (status === 'passing' && entry.attention) return false;
      if (!q) return true;
      const haystack = [
        entry.item.query,
        entry.item.answer,
        entry.item.reference_answer,
        ...entry.item.expected_doc_ids,
        ...entry.item.retrieved_filenames,
        ...entry.item.retrieved_doc_ids,
      ]
        .join(' ')
        .toLowerCase();
      return haystack.includes(q);
    });
  });

  ngOnInit(): void {
    this.refresh();
  }

  refresh(): void {
    this.api.listKnowledgeBases().subscribe({
      next: (kbs) => {
        this.knowledgeBases.set(kbs);
        if (kbs.length > 0 && !kbs.some((k) => k.id === this.buildConfig.kb_id)) {
          const withDocs = kbs.find((k) => k.doc_count > 0) ?? kbs[0];
          this.buildConfig.kb_id = withDocs.id;
        }
      },
    });
    this.api.listDatasets().subscribe({
      next: (ds) => {
        this.datasets.set(ds);
        if (ds.length > 0 && !ds.some((d) => d.name === this.selectedDataset)) {
          this.selectedDataset = ds[0].name;
        }
      },
    });
    this.api.listEvalRuns().subscribe({
      next: (runs) => {
        this.evalRuns.set(runs);
        if (runs.length > 0 && !this.selectedRun() && !this.loadingRunDetail() && !this.userClosedDetail) {
          this.selectRun(runs[0].run_id);
        }
      },
    });
    this.api.listTraces(50).subscribe({
      next: (t) => this.traces.set(t),
    });
    this.api.getTracesSummary().subscribe({
      next: (s) => this.tracesSummary.set(s),
    });
  }

  selectRun(runId: string): void {
    if (!runId) return;
    this.userClosedDetail = false;
    this.loadingRunDetail.set(true);
    this.runDetailError.set('');
    this.api.getEvalRun(runId).subscribe({
      next: (detail) => {
        this.loadingRunDetail.set(false);
        this.applyRunDetail(detail);
      },
      error: (err) => {
        this.loadingRunDetail.set(false);
        this.runDetailError.set(err?.error?.error ?? `Failed to load evaluation run ${runId}`);
      },
    });
  }

  closeRunDetail(): void {
    this.userClosedDetail = true;
    this.selectedRun.set(null);
    this.runDetailError.set('');
    this.expandedCases.set({});
  }

  private applyRunDetail(detail: EvalRunDetail): void {
    this.userClosedDetail = false;
    this.selectedRun.set(detail);
    this.selectedCategory.set('all');
    this.statusFilter.set('all');
    this.querySearch.set('');
    this.expandedCases.set({});
  }

  triggerEval(): void {
    this.runningEval.set(true);
    this.evalError.set('');
    this.api.runEval(this.selectedDataset, 4).subscribe({
      next: (detail) => {
        this.runningEval.set(false);
        this.applyRunDetail(detail);
        this.refresh();
      },
      error: (err) => {
        this.runningEval.set(false);
        this.evalError.set(err?.error?.error ?? 'Evaluation run failed');
      },
    });
  }

  toggleCase(idx: number): void {
    this.expandedCases.update((prev) => ({ ...prev, [idx]: !prev[idx] }));
  }

  isExpanded(idx: number): boolean {
    return !!this.expandedCases()[idx];
  }

  hasExpandedCases(): boolean {
    return Object.values(this.expandedCases()).some(Boolean);
  }

  expandAllVisible(): void {
    const next: Record<number, boolean> = { ...this.expandedCases() };
    for (const entry of this.filteredCases()) {
      next[entry.idx] = true;
    }
    this.expandedCases.set(next);
  }

  collapseAll(): void {
    this.expandedCases.set({});
  }

  isUnanswerable(c: EvalCaseResult): boolean {
    return c.expected_doc_ids.length === 0 || c.category === 'unanswerable';
  }

  private needsAttention(c: EvalCaseResult): boolean {
    if (this.isUnanswerable(c)) {
      const missedAbstention = !!c.grade_decision && c.grade_decision !== 'fallback';
      return missedAbstention || c.faithfulness < 0.7 || c.relevance < 0.7;
    }
    return c.recall_at_k < 0.7 || c.faithfulness < 0.7 || c.relevance < 0.7 || c.citation_validity < 0.7;
  }

  retrievedDisplayList(c: EvalCaseResult): string[] {
    return c.retrieved_filenames.length > 0 ? c.retrieved_filenames : c.retrieved_doc_ids;
  }

  isExpectedHit(c: EvalCaseResult, expectedId: string): boolean {
    return c.retrieved_filenames.includes(expectedId) || c.retrieved_doc_ids.includes(expectedId);
  }

  isRetrievedHit(c: EvalCaseResult, idx: number): boolean {
    const fname = c.retrieved_filenames[idx];
    const did = c.retrieved_doc_ids[idx];
    return (!!fname && c.expected_doc_ids.includes(fname)) || (!!did && c.expected_doc_ids.includes(did));
  }

  formatCategory(cat: string): string {
    if (!cat) return 'General';
    if (cat === 'multi_hop') return 'Multi-hop';
    return cat.charAt(0).toUpperCase() + cat.slice(1);
  }

  formatPct(v: number): string {
    return `${(v * 100).toFixed(1)}%`;
  }

  formatMarkdown(raw: string): string {
    return renderMarkdown(raw);
  }

  async generateDataset(): Promise<void> {
    if (this.buildingDataset()) return;
    this.buildingDataset.set(true);
    this.buildError.set('');
    this.buildDoneMsg.set('');
    this.budgetPlan.set(null);
    this.agentLogs.set([]);

    try {
      await this.api.generateDatasetStream(this.buildConfig, {
        onBudget: (plan) => this.budgetPlan.set(plan),
        onStep: (agent, detail) => {
          this.agentLogs.update((logs) => [...logs, { agent, detail }]);
        },
        onSource: (title, url, chars) => {
          this.agentLogs.update((logs) => [
            ...logs,
            { agent: 'Source', detail: `${title} (${chars} chars) - ${url}` },
          ]);
        },
        onDone: (res) => {
          this.buildDoneMsg.set(`Saved '${res.dataset_name}' with ${res.total_cases} verified cases (${res.file_path}).`);
          this.selectedDataset = res.dataset_name;
          this.refresh();
        },
        onError: (msg) => this.buildError.set(msg),
      });
    } catch (e: any) {
      this.buildError.set(e?.message ?? 'Dataset generation failed');
    } finally {
      this.buildingDataset.set(false);
    }
  }
}
