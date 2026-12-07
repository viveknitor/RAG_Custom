import { TestBed } from '@angular/core/testing';
import { provideHttpClient } from '@angular/common/http';
import { HttpTestingController, provideHttpClientTesting } from '@angular/common/http/testing';
import { ObservabilityDashboardComponent } from './observability-dashboard.component';
import { EvalRunDetail, EvalRunSummary } from '../../core/services/rag-api.service';

describe('ObservabilityDashboardComponent', () => {
  let httpMock: HttpTestingController;

  const sampleRuns: EvalRunSummary[] = [
    {
      run_id: 'eval_abc123',
      dataset_name: 'rag_tech_eval',
      llm_model: 'gemini-flash-lite-latest',
      embed_model: 'gemini-embedding-001',
      top_k: 4,
      total_cases: 2,
      unanswerable_cases: 1,
      recall_at_k: 1.0,
      precision_at_k: 0.5,
      mrr: 1.0,
      ndcg_at_k: 1.0,
      faithfulness: 0.9,
      relevance: 0.9,
      context_precision: 0.85,
      citation_validity: 1.0,
      abstention_accuracy: 1.0,
      created_at: '2026-12-07 09:00:00',
    },
  ];

  const sampleDetail: EvalRunDetail = {
    run_id: 'eval_abc123',
    dataset_name: 'rag_tech_eval',
    llm_model: 'gemini-flash-lite-latest',
    embed_model: 'gemini-embedding-001',
    top_k: 4,
    total_cases: 2,
    unanswerable_cases: 1,
    created_at: '2026-12-07 09:00:00',
    summary: {
      recall_at_k: 1.0,
      precision_at_k: 0.5,
      mrr: 1.0,
      ndcg_at_k: 1.0,
      faithfulness: 0.9,
      relevance: 0.9,
      context_precision: 0.85,
      citation_validity: 1.0,
      abstention_accuracy: 1.0,
    },
    category_summary: [
      {
        category: 'factual',
        count: 1,
        answerable_count: 1,
        unanswerable_count: 0,
        recall_at_k: 1.0,
        precision_at_k: 0.5,
        mrr: 1.0,
        ndcg_at_k: 1.0,
        faithfulness: 0.95,
        relevance: 0.92,
        context_precision: 0.9,
        citation_validity: 1.0,
        abstention_accuracy: -1.0,
      },
      {
        category: 'unanswerable',
        count: 1,
        answerable_count: 0,
        unanswerable_count: 1,
        recall_at_k: 0.0,
        precision_at_k: 0.0,
        mrr: 0.0,
        ndcg_at_k: 0.0,
        faithfulness: 0.5,
        relevance: 0.85,
        context_precision: 0.8,
        citation_validity: 1.0,
        abstention_accuracy: 1.0,
      },
    ],
    results: [
      {
        id: 1,
        query: 'What protocol is MCP built on?',
        category: 'factual',
        complexity: 'basic',
        grade_decision: 'generate',
        expected_doc_ids: ['web_architecture.md'],
        retrieved_doc_ids: ['doc_1'],
        retrieved_filenames: ['web_architecture.md'],
        recall_at_k: 1.0,
        precision_at_k: 0.5,
        mrr: 1.0,
        ndcg_at_k: 1.0,
        faithfulness: 0.95,
        relevance: 0.92,
        context_precision: 0.9,
        citation_validity: 1.0,
        reference_answer: 'MCP is built on JSON-RPC.',
        answer: 'MCP uses JSON-RPC [web_architecture.md#0].',
      },
      {
        id: 2,
        query: 'What is the gRPC multi-region config in MCP?',
        category: 'unanswerable',
        complexity: 'advanced',
        grade_decision: 'fallback',
        expected_doc_ids: [],
        retrieved_doc_ids: [],
        retrieved_filenames: [],
        recall_at_k: 0.0,
        precision_at_k: 0.0,
        mrr: 0.0,
        ndcg_at_k: 0.0,
        faithfulness: 0.5,
        relevance: 0.85,
        context_precision: 0.8,
        citation_validity: 1.0,
        reference_answer: 'Insufficient context.',
        answer: 'No sufficiently relevant documents were found.',
      },
    ],
  };

  beforeEach(async () => {
    await TestBed.configureTestingModule({
      imports: [ObservabilityDashboardComponent],
      providers: [provideHttpClient(), provideHttpClientTesting()],
    }).compileComponents();

    httpMock = TestBed.inject(HttpTestingController);
  });

  afterEach(() => {
    httpMock.verify();
  });

  function flushInitialLoad() {
    httpMock.expectOne('/api/v1/kbs').flush([]);
    httpMock.expectOne('/api/v1/datasets').flush([{ name: 'default', case_count: 3, file_path: '', config: {}, created_at: 'starter' }]);
    httpMock.expectOne('/api/v1/evals/runs').flush(sampleRuns);
    httpMock.expectOne('/api/v1/traces?limit=50').flush([]);
    httpMock.expectOne('/api/v1/traces/summary').flush({
      count: 0,
      total_tokens: 0,
      fallback_count: 0,
      ttft_p50_ms: 0,
      ttft_p95_ms: 0,
      ttft_p99_ms: 0,
      retrieval_p50_ms: 0,
      retrieval_p95_ms: 0,
    });
    httpMock.expectOne('/api/v1/evals/runs/eval_abc123').flush(sampleDetail);
  }

  it('auto-loads latest eval run per-query cases and expands source/answer comparison', async () => {
    const fixture = TestBed.createComponent(ObservabilityDashboardComponent);
    fixture.detectChanges();
    flushInitialLoad();
    await fixture.whenStable();
    fixture.detectChanges();

    const el = fixture.nativeElement as HTMLElement;
    expect(el.textContent).toContain('Per-Query Evaluation Breakdown');
    expect(el.textContent).toContain('What protocol is MCP built on?');
    expect(el.textContent).toContain('What is the gRPC multi-region config in MCP?');

    // Expand first query row
    const detailBtns = Array.from(el.querySelectorAll('.cases-table button'));
    expect(detailBtns.length).toBe(2);
    (detailBtns[0] as HTMLButtonElement).click();
    fixture.detectChanges();

    expect(el.textContent).toContain('Expected Sources');
    expect(el.textContent).toContain('Retrieved Sources');
    expect(el.textContent).toContain('MCP is built on JSON-RPC.');
    expect(el.textContent).toContain('MCP uses JSON-RPC');

    // Filter by Needs attention (case 2 has faithfulness 0.5)
    fixture.componentInstance.statusFilter.set('attention');
    fixture.detectChanges();
    const visibleQueries = Array.from(el.querySelectorAll('.case-query-cell')).map((n) => n.textContent?.trim());
    expect(visibleQueries).toEqual(['What is the gRPC multi-region config in MCP?']);

    // Filter by category factual + reset status
    fixture.componentInstance.statusFilter.set('all');
    fixture.componentInstance.selectedCategory.set('factual');
    fixture.detectChanges();
    const factualQueries = Array.from(el.querySelectorAll('.case-query-cell')).map((n) => n.textContent?.trim());
    expect(factualQueries).toEqual(['What protocol is MCP built on?']);
  });

  it('displays returned per-query results immediately after triggerEval', async () => {
    const fixture = TestBed.createComponent(ObservabilityDashboardComponent);
    fixture.detectChanges();
    flushInitialLoad();
    await fixture.whenStable();

    fixture.componentInstance.triggerEval();
    const runReq = httpMock.expectOne('/api/v1/evals/run');
    expect(runReq.request.method).toBe('POST');
    const newDetail: EvalRunDetail = {
      ...sampleDetail,
      run_id: 'eval_new999',
      results: [
        {
          ...sampleDetail.results[0],
          query: 'Freshly executed query?',
        },
      ],
      total_cases: 1,
    };
    runReq.flush(newDetail);

    // refresh() follows runEval completion
    httpMock.expectOne('/api/v1/kbs').flush([]);
    httpMock.expectOne('/api/v1/datasets').flush([]);
    httpMock.expectOne('/api/v1/evals/runs').flush([{ ...sampleRuns[0], run_id: 'eval_new999' }]);
    httpMock.expectOne('/api/v1/traces?limit=50').flush([]);
    httpMock.expectOne('/api/v1/traces/summary').flush({
      count: 0,
      total_tokens: 0,
      fallback_count: 0,
      ttft_p50_ms: 0,
      ttft_p95_ms: 0,
      ttft_p99_ms: 0,
      retrieval_p50_ms: 0,
      retrieval_p95_ms: 0,
    });
    fixture.detectChanges();

    const el = fixture.nativeElement as HTMLElement;
    expect(el.textContent).toContain('eval_new999');
    expect(el.textContent).toContain('Freshly executed query?');
  });
});
