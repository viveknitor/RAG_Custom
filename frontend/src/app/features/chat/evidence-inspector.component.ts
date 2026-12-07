import { Component, Input } from '@angular/core';
import { CommonModule } from '@angular/common';
import { QueryMetrics, RetrievedSource } from '../../core/services/rag-api.service';

export interface GraphStepView {
  step: string;
  detail: string;
}

@Component({
  selector: 'app-evidence-inspector',
  standalone: true,
  imports: [CommonModule],
  template: `
    <aside class="inspector" aria-label="Evidence and StateGraph trace inspector">
      <div class="inspector-header">
        <h2>Evidence &amp; Trace</h2>
        @if (metrics) {
          <span
            class="decision-badge mono"
            [class.generate]="metrics.grade_decision === 'generate'"
            [class.fallback]="metrics.grade_decision !== 'generate'"
          >
            {{ metrics.grade_decision }}
          </span>
        }
      </div>

      <section class="panel-section">
        <h3>StateGraph Execution</h3>
        @if (steps.length === 0) {
          <p class="empty-hint">Submit a query to inspect retrieval and grading steps.</p>
        } @else {
          <ol class="step-list">
            @for (s of steps; track $index) {
              <li class="step-item">
                <span class="step-node mono">{{ s.step }}</span>
                <span class="step-detail">{{ s.detail }}</span>
              </li>
            }
          </ol>
        }
      </section>

      <section class="panel-section">
        <h3>Retrieved Chunks ({{ sources.length }})</h3>
        @if (sources.length === 0) {
          <p class="empty-hint">No chunks retrieved yet.</p>
        } @else {
          <div class="source-list">
            @for (src of sources; track src.chunk_id) {
              <details class="source-item">
                <summary class="source-summary" [title]="src.filename + '#' + src.chunk_index">
                  <span class="source-left">
                    <span class="chevron" aria-hidden="true"></span>
                    <span class="source-file mono">{{ src.filename }}</span>
                    <span class="source-idx mono">#{{ src.chunk_index }}</span>
                  </span>
                  <span class="source-score mono">{{ (src.score * 100).toFixed(1) }}%</span>
                </summary>
                <div class="score-bar-track">
                  <div class="score-bar-fill" [style.width.%]="Math.max(0, Math.min(100, src.score * 100))"></div>
                </div>
                <pre class="source-content">{{ src.content }}</pre>
              </details>
            }
          </div>
        }
      </section>

      @if (metrics) {
        <section class="panel-section">
          <h3>Telemetry</h3>
          <dl class="metrics-grid mono">
            <div class="metric-row">
              <dt>Embed</dt>
              <dd>{{ metrics.embed_latency_ms.toFixed(1) }} ms</dd>
            </div>
            <div class="metric-row">
              <dt>HNSW Search</dt>
              <dd>{{ metrics.retrieval_latency_ms.toFixed(2) }} ms</dd>
            </div>
            <div class="metric-row">
              <dt>TTFT</dt>
              <dd>{{ metrics.ttft_ms.toFixed(0) }} ms</dd>
            </div>
            <div class="metric-row">
              <dt>Generation</dt>
              <dd>{{ metrics.generation_latency_ms.toFixed(0) }} ms</dd>
            </div>
            <div class="metric-row">
              <dt>Tokens (in/out)</dt>
              <dd>{{ metrics.prompt_tokens }} / {{ metrics.completion_tokens }}</dd>
            </div>
            <div class="metric-row">
              <dt>Top Score</dt>
              <dd>{{ metrics.top_score.toFixed(3) }}</dd>
            </div>
          </dl>
        </section>
      }
    </aside>
  `,
  styles: [`
    :host {
      display: block;
      height: 100%;
      min-height: 0;
      overflow: hidden;
    }
    .inspector {
      height: 100%;
      min-height: 0;
      overflow-y: auto;
      overflow-x: hidden;
      background: var(--surface);
      border-left: 1px solid var(--rule);
      padding: 20px;
      display: flex;
      flex-direction: column;
      gap: 20px;
    }
    .inspector-header {
      display: flex;
      align-items: center;
      justify-content: space-between;
      padding-bottom: 12px;
      border-bottom: 1px solid var(--rule);
    }
    .inspector-header h2 {
      font-size: 15px;
      font-weight: 600;
    }
    .decision-badge {
      font-size: 12px;
      padding: 2px 8px;
      border-radius: 3px;
      border: 1px solid var(--rule);
    }
    .decision-badge.generate {
      color: var(--verdigris);
      background: var(--verdigris-soft);
      border-color: #99F6E4;
    }
    .decision-badge.fallback {
      color: var(--amber);
      background: var(--amber-soft);
      border-color: #FDE68A;
    }
    .panel-section h3 {
      font-size: 13px;
      font-weight: 600;
      color: var(--muted);
      margin-bottom: 10px;
    }
    .empty-hint {
      font-size: 13px;
      color: var(--muted);
    }
    .step-list {
      margin: 0;
      padding: 0 0 0 12px;
      list-style: none;
      display: flex;
      flex-direction: column;
      gap: 10px;
      border-left: 2px solid var(--rule);
    }
    .step-item {
      position: relative;
      display: flex;
      flex-direction: column;
      gap: 2px;
      padding-left: 8px;
    }
    .step-item::before {
      content: '';
      position: absolute;
      left: -17px;
      top: 5px;
      width: 8px;
      height: 8px;
      border-radius: 50%;
      background: var(--cobalt);
      border: 2px solid var(--surface);
    }
    .step-node {
      font-size: 12px;
      font-weight: 600;
      color: var(--cobalt);
    }
    .step-detail {
      font-size: 12px;
      color: var(--muted);
      line-height: 1.4;
      overflow-wrap: anywhere;
    }
    .source-list {
      display: flex;
      flex-direction: column;
      gap: 8px;
    }
    .source-item {
      border: 1px solid var(--rule);
      border-radius: 6px;
      padding: 8px 10px;
      background: var(--paper);
    }
    .source-summary {
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 8px;
      cursor: pointer;
      font-size: 12px;
      list-style: none;
    }
    .source-summary::-webkit-details-marker {
      display: none;
    }
    .source-left {
      display: flex;
      align-items: center;
      gap: 5px;
      min-width: 0;
      flex: 1;
    }
    .chevron {
      width: 0;
      height: 0;
      border-top: 4px solid transparent;
      border-bottom: 4px solid transparent;
      border-left: 5px solid var(--muted);
      flex-shrink: 0;
      transition: transform 120ms ease;
    }
    details[open] .chevron {
      transform: rotate(90deg);
    }
    .source-file {
      font-weight: 500;
      color: var(--ink);
      min-width: 0;
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
    }
    .source-idx {
      color: var(--cobalt);
      font-weight: 500;
      flex-shrink: 0;
    }
    .source-score {
      color: var(--verdigris);
      font-weight: 600;
      flex-shrink: 0;
    }
    .score-bar-track {
      height: 3px;
      background: var(--rule);
      margin: 6px 0 0;
      border-radius: 2px;
      overflow: hidden;
    }
    .score-bar-fill {
      height: 100%;
      background: var(--verdigris);
    }
    .source-content {
      margin: 8px 0 0;
      padding: 8px 10px;
      background: var(--surface);
      border: 1px solid var(--rule);
      border-radius: 4px;
      font-family: var(--font-mono);
      font-size: 11.5px;
      line-height: 1.45;
      color: var(--ink);
      max-height: 220px;
      overflow: auto;
      white-space: pre;
    }
    .metrics-grid {
      margin: 0;
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 8px;
    }
    .metric-row {
      padding: 8px;
      background: var(--paper);
      border: 1px solid var(--rule);
      border-radius: 4px;
    }
    .metric-row dt {
      font-size: 11px;
      color: var(--muted);
    }
    .metric-row dd {
      margin: 2px 0 0;
      font-size: 13px;
      font-weight: 500;
      color: var(--ink);
    }
  `]
})
export class EvidenceInspectorComponent {
  @Input() steps: GraphStepView[] = [];
  @Input() sources: RetrievedSource[] = [];
  @Input() metrics: QueryMetrics | null = null;
  protected readonly Math = Math;
}
