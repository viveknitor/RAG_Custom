import { Component, ElementRef, EventEmitter, OnInit, Output, ViewChild, inject, signal } from '@angular/core';
import { CommonModule } from '@angular/common';
import { FormsModule } from '@angular/forms';
import { KnowledgeBaseItem, QueryMetrics, RagApiService, RetrievedSource } from '../../core/services/rag-api.service';
import { renderMarkdown } from '../../core/utils/markdown';
import { EvidenceInspectorComponent, GraphStepView } from './evidence-inspector.component';

interface ChatMessage {
  id: string;
  role: 'user' | 'assistant';
  text: string;
  rawQuery?: string;
  clarificationHint?: string;
  suggestedQueries?: string[];
  sources?: RetrievedSource[];
  metrics?: QueryMetrics;
  steps?: GraphStepView[];
  error?: string;
}

@Component({
  selector: 'app-chat-container',
  standalone: true,
  imports: [CommonModule, FormsModule, EvidenceInspectorComponent],
  template: `
    <div class="chat-layout">
      <section class="chat-main" aria-label="Chat workspace">
        <header class="workspace-header">
          <div class="header-title">
            <h1>Chat &amp; Citation Workspace</h1>
            <p class="subtitle">Grounded answers streamed from C++ Drogon StateGraph and HNSW index.</p>
          </div>
          <div class="header-actions">
            <label class="topk-control">
              <span>Knowledge Base</span>
              <select [(ngModel)]="selectedKbId" [disabled]="streaming()">
                <option value="">All Knowledge Bases</option>
                @for (kb of knowledgeBases(); track kb.id) {
                  <option [value]="kb.id">{{ kb.name }} ({{ kb.doc_count }})</option>
                }
              </select>
            </label>
            <label class="topk-control">
              <span>Top K</span>
              <select [(ngModel)]="topK" [disabled]="streaming()">
                <option [ngValue]="2">2</option>
                <option [ngValue]="4">4</option>
                <option [ngValue]="6">6</option>
                <option [ngValue]="8">8</option>
              </select>
            </label>
            <button type="button" class="btn" (click)="startNewThread()" [disabled]="streaming() || messages().length === 0">
              New chat
            </button>
          </div>
        </header>

        <div class="messages-scroll" #messagesScroll>
          @if (messages().length === 0) {
            <div class="empty-state">
              <h2>Ask a question about your indexed documents</h2>
              <p>Each response shows the retrieved chunks, cosine similarity scores, and StateGraph execution path in the inspector.</p>
              <div class="starter-prompts">
                <button type="button" class="btn" (click)="usePrompt('Summarize the core concepts and architecture in the indexed documents.')">
                  Summarize core concepts &amp; architecture
                </button>
                <button type="button" class="btn" (click)="usePrompt('What evaluation metrics and observability practices are recommended?')">
                  Evaluation metrics &amp; observability
                </button>
              </div>
            </div>
          } @else {
            <div class="message-list">
              @for (msg of messages(); track msg.id) {
                <article
                  class="message"
                  [class.user-message]="msg.role === 'user'"
                  [class.assistant-message]="msg.role === 'assistant'"
                  [class.active-inspect]="msg.role === 'assistant' && selectedMessageId() === msg.id"
                  (click)="selectMessage(msg)"
                >
                  <div class="message-meta">
                    <span class="role-label">{{ msg.role === 'user' ? 'You' : 'Assistant' }}</span>
                    @if (msg.metrics) {
                      <span class="mono telemetry-inline">
                        {{ msg.metrics.ttft_ms.toFixed(0) }}ms TTFT · {{ msg.metrics.total_tokens }} tok
                      </span>
                    }
                  </div>

                  @if (msg.role === 'assistant') {
                    @if (shouldShowRewrite(msg)) {
                      <div class="rewrite-note">
                        <span class="rewrite-label">Searched as</span>
                        <span class="mono">{{ msg.metrics?.standalone_query }}</span>
                        @if (msg.metrics?.retry_attempted) {
                          <span class="retry-tag mono">retried</span>
                        }
                      </div>
                    }
                    @if (!msg.text && !msg.error && streaming()) {
                      <div class="streaming-status mono">
                        <span class="pulse-dot"></span>
                        <span>{{ msg.steps && msg.steps.length ? msg.steps[msg.steps.length - 1].detail : 'Running StateGraph...' }}</span>
                      </div>
                    } @else {
                      <div class="message-body md-body" [innerHTML]="formatMarkdown(msg.text)"></div>
                    }
                    @if (msg.suggestedQueries && msg.suggestedQueries.length > 0) {
                      <div class="suggestions-box" (click)="$event.stopPropagation()">
                        <div class="suggestions-title">Try a clearer or KB-focused question</div>
                        <div class="suggestion-chips">
                          @for (sq of msg.suggestedQueries; track $index) {
                            <button
                              type="button"
                              class="suggestion-btn"
                              [disabled]="streaming()"
                              (click)="usePrompt(sq)"
                            >
                              {{ sq }}
                            </button>
                          }
                        </div>
                      </div>
                    }
                  } @else {
                    <div class="message-body user-body">{{ msg.text }}</div>
                  }

                  @if (msg.error) {
                    <p class="error-banner">{{ msg.error }}</p>
                  }

                  @if (msg.sources && msg.sources.length > 0) {
                    <div class="citation-strip">
                      @for (s of msg.sources; track s.chunk_id) {
                        <span class="citation-tag mono" [title]="s.filename + '#' + s.chunk_index + ' (' + (s.score * 100).toFixed(1) + '%)'">
                          <span class="cite-file">{{ s.filename }}#{{ s.chunk_index }}</span>
                          <span class="cite-score">{{ (s.score * 100).toFixed(0) }}%</span>
                        </span>
                      }
                    </div>
                  }
                </article>
              }
            </div>
          }
        </div>

        <form class="composer" (ngSubmit)="sendQuery()">
          <textarea
            [(ngModel)]="draftQuery"
            name="query"
            rows="2"
            placeholder="Ask a question about your documents..."
            [disabled]="streaming()"
            (keydown.enter)="onEnter($event)"
          ></textarea>
          <button type="submit" class="btn btn-primary" [disabled]="streaming() || !draftQuery.trim()">
            {{ streaming() ? 'Streaming...' : 'Ask a question' }}
          </button>
        </form>
      </section>

      <app-evidence-inspector
        class="inspector-pane"
        [steps]="activeSteps()"
        [sources]="activeSources()"
        [metrics]="activeMetrics()"
      />
    </div>
  `,
  styles: [`
    :host {
      display: block;
      height: 100%;
      min-height: 0;
      overflow: hidden;
    }
    .chat-layout {
      display: grid;
      grid-template-columns: minmax(0, 1fr) 360px;
      height: 100%;
      min-height: 0;
      overflow: hidden;
    }
    .chat-main {
      display: flex;
      flex-direction: column;
      height: 100%;
      min-height: 0;
      min-width: 0;
      overflow: hidden;
    }
    .workspace-header {
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 12px 16px;
      padding: 14px 24px;
      border-bottom: 1px solid var(--rule);
      background: var(--surface);
      flex-shrink: 0;
    }
    .header-title {
      min-width: 0;
      flex: 1 1 220px;
    }
    .header-actions {
      display: flex;
      align-items: center;
      gap: 10px;
      flex-shrink: 0;
    }
    .workspace-header h1 {
      font-size: 18px;
    }
    .subtitle {
      font-size: 13px;
      color: var(--muted);
      margin-top: 2px;
    }
    .topk-control {
      display: flex;
      align-items: center;
      gap: 8px;
      font-size: 13px;
      color: var(--muted);
    }
    .topk-control select {
      padding: 4px 8px;
      border: 1px solid var(--rule);
      border-radius: 4px;
      background: var(--surface);
      color: var(--ink);
    }
    .messages-scroll {
      flex: 1 1 0;
      min-height: 0;
      overflow-y: auto;
      padding: 24px 28px;
    }
    .empty-state {
      max-width: 64ch;
      padding: 24px;
      background: var(--surface);
      border: 1px solid var(--rule);
      border-radius: 4px;
    }
    .empty-state h2 {
      font-size: 16px;
      margin-bottom: 8px;
    }
    .empty-state p {
      font-size: 14px;
      color: var(--muted);
      margin-bottom: 16px;
    }
    .starter-prompts {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
    }
    .message-list {
      display: flex;
      flex-direction: column;
      gap: 14px;
      max-width: 76ch;
      margin: 0 auto;
    }
    .message {
      padding: 14px 18px;
      border-radius: 6px;
    }
    .message.user-message {
      align-self: flex-end;
      max-width: 82%;
      background: var(--cobalt-soft);
      border: 1px solid #BFDBFE;
      border-radius: 10px 10px 2px 10px;
      padding: 10px 14px;
    }
    .message.assistant-message {
      background: var(--surface);
      border: 1px solid var(--rule);
      border-left: 3px solid transparent;
      cursor: pointer;
      transition: border-color 120ms ease;
    }
    .message.assistant-message:hover {
      border-color: #CBD5E1;
    }
    .message.active-inspect {
      border-left-color: var(--cobalt);
    }
    .streaming-status {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      font-size: 12px;
      color: var(--muted);
      padding: 4px 0;
    }
    .pulse-dot {
      width: 7px;
      height: 7px;
      border-radius: 50%;
      background: var(--cobalt);
      animation: pulse 1.2s ease-in-out infinite;
    }
    @keyframes pulse {
      0%, 100% { opacity: 0.35; }
      50% { opacity: 1; }
    }
    .message-meta {
      display: flex;
      justify-content: space-between;
      align-items: center;
      margin-bottom: 8px;
      font-size: 12px;
    }
    .role-label {
      font-weight: 600;
      color: var(--ink);
    }
    .telemetry-inline {
      color: var(--muted);
    }
    .message-body {
      font-size: 15px;
      line-height: 1.6;
      max-width: 72ch;
      overflow-wrap: anywhere;
    }
    .user-body {
      white-space: pre-wrap;
    }
    .rewrite-note {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 6px;
      margin-bottom: 8px;
      padding: 5px 8px;
      background: var(--paper);
      border: 1px solid var(--rule);
      border-radius: 4px;
      font-size: 12px;
      color: var(--muted);
    }
    .rewrite-label {
      font-weight: 500;
    }
    .retry-tag {
      padding: 1px 6px;
      border-radius: 3px;
      background: var(--amber-soft);
      color: var(--amber);
      border: 1px solid #FDE68A;
      font-size: 11px;
    }
    .suggestions-box {
      margin-top: 12px;
      padding-top: 10px;
      border-top: 1px solid var(--rule);
    }
    .suggestions-title {
      font-size: 12px;
      font-weight: 600;
      color: var(--muted);
      margin-bottom: 8px;
    }
    .suggestion-chips {
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
    }
    .suggestion-btn {
      text-align: left;
      padding: 6px 10px;
      border: 1px solid #BFDBFE;
      background: var(--cobalt-soft);
      color: var(--cobalt);
      border-radius: 4px;
      font-size: 12px;
      font-weight: 500;
      cursor: pointer;
    }
    .suggestion-btn:hover:not(:disabled) {
      background: #DBEAFE;
    }
    .suggestion-btn:disabled {
      opacity: 0.55;
      cursor: not-allowed;
    }
    .error-banner {
      margin-top: 8px;
      padding: 8px 10px;
      background: #FEF2F2;
      border: 1px solid #FECACA;
      color: #991B1B;
      border-radius: 4px;
      font-size: 13px;
    }
    .citation-strip {
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
      margin-top: 12px;
      padding-top: 10px;
      border-top: 1px solid var(--rule);
    }
    .citation-tag {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      max-width: 240px;
      font-size: 11px;
      padding: 2px 8px;
      background: var(--paper);
      border: 1px solid var(--rule);
      color: var(--ink);
      border-radius: 4px;
    }
    .cite-file {
      min-width: 0;
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
      color: var(--cobalt);
    }
    .cite-score {
      flex-shrink: 0;
      color: var(--verdigris);
      font-weight: 500;
    }
    .composer {
      display: flex;
      gap: 12px;
      align-items: flex-end;
      padding: 16px 28px;
      background: var(--surface);
      border-top: 1px solid var(--rule);
    }
    .composer textarea {
      flex: 1;
      resize: vertical;
      min-height: 46px;
      max-height: 160px;
      padding: 10px 12px;
      border: 1px solid var(--rule);
      border-radius: 4px;
      background: var(--paper);
      color: var(--ink);
    }
    @media (max-width: 960px) {
      .chat-layout {
        grid-template-columns: 1fr;
        grid-template-rows: 1fr auto;
      }
      .inspector-pane {
        max-height: 42vh;
        border-left: none;
        border-top: 1px solid var(--rule);
      }
    }
  `]
})
export class ChatContainerComponent implements OnInit {
  private api = inject(RagApiService);
  @Output() queryCompleted = new EventEmitter<void>();
  @ViewChild('messagesScroll') private messagesScroll?: ElementRef<HTMLDivElement>;

  knowledgeBases = signal<KnowledgeBaseItem[]>([]);
  messages = signal<ChatMessage[]>([]);
  streaming = signal(false);
  selectedMessageId = signal<string | null>(null);
  activeSteps = signal<GraphStepView[]>([]);
  activeSources = signal<RetrievedSource[]>([]);
  activeMetrics = signal<QueryMetrics | null>(null);

  draftQuery = '';
  selectedKbId = '';
  topK = 6;
  private threadId = 'th_' + Math.random().toString(36).slice(2, 10);

  ngOnInit(): void {
    this.api.listKnowledgeBases().subscribe({
      next: (kbs) => this.knowledgeBases.set(kbs),
    });
  }

  formatMarkdown(text: string): string {
    return renderMarkdown(text);
  }

  shouldShowRewrite(msg: ChatMessage): boolean {
    const rewritten = (msg.metrics?.standalone_query ?? '').trim();
    const raw = (msg.rawQuery ?? '').trim();
    return Boolean(rewritten) && rewritten.toLowerCase() !== raw.toLowerCase();
  }

  startNewThread(): void {
    if (this.streaming()) return;
    this.messages.set([]);
    this.selectedMessageId.set(null);
    this.activeSteps.set([]);
    this.activeSources.set([]);
    this.activeMetrics.set(null);
    this.threadId = 'th_' + Math.random().toString(36).slice(2, 10);
  }

  private scrollToBottom(): void {
    queueMicrotask(() => {
      const el = this.messagesScroll?.nativeElement;
      if (el) el.scrollTop = el.scrollHeight;
    });
  }

  usePrompt(text: string): void {
    this.draftQuery = text;
    this.sendQuery();
  }

  onEnter(event: Event): void {
    const ke = event as KeyboardEvent;
    if (!ke.shiftKey) {
      ke.preventDefault();
      this.sendQuery();
    }
  }

  selectMessage(msg: ChatMessage): void {
    if (msg.role !== 'assistant') return;
    this.selectedMessageId.set(msg.id);
    this.activeSteps.set(msg.steps ?? []);
    this.activeSources.set(msg.sources ?? []);
    this.activeMetrics.set(msg.metrics ?? null);
  }

  async sendQuery(): Promise<void> {
    const query = this.draftQuery.trim();
    if (!query || this.streaming()) return;

    this.draftQuery = '';
    this.streaming.set(true);

    const userMsg: ChatMessage = { id: 'u_' + Date.now(), role: 'user', text: query };
    const assistantId = 'a_' + Date.now();
    const assistantMsg: ChatMessage = {
      id: assistantId,
      role: 'assistant',
      text: '',
      rawQuery: query,
      sources: [],
      steps: [],
    };

    this.messages.update((list) => [...list, userMsg, assistantMsg]);
    this.selectedMessageId.set(assistantId);
    this.activeSteps.set([]);
    this.activeSources.set([]);
    this.activeMetrics.set(null);
    this.scrollToBottom();

    try {
      await this.api.streamQuery(query, this.threadId, this.topK, {
        onStep: (step, detail) => {
          this.activeSteps.update((s) => [...s, { step, detail }]);
          this.messages.update((list) =>
            list.map((m) => (m.id === assistantId ? { ...m, steps: this.activeSteps() } : m))
          );
        },
        onSources: (sources) => {
          this.activeSources.set(sources);
          this.messages.update((list) =>
            list.map((m) => (m.id === assistantId ? { ...m, sources } : m))
          );
        },
        onSuggestions: (hint, suggestions) => {
          this.messages.update((list) =>
            list.map((m) =>
              m.id === assistantId
                ? { ...m, clarificationHint: hint, suggestedQueries: suggestions }
                : m
            )
          );
        },
        onToken: (token) => {
          this.messages.update((list) =>
            list.map((m) => (m.id === assistantId ? { ...m, text: m.text + token } : m))
          );
          this.scrollToBottom();
        },
        onMetrics: (metrics) => {
          this.activeMetrics.set(metrics);
          this.messages.update((list) =>
            list.map((m) => (m.id === assistantId ? { ...m, metrics } : m))
          );
        },
        onError: (err) => {
          this.messages.update((list) =>
            list.map((m) => (m.id === assistantId ? { ...m, error: err } : m))
          );
        },
        onDone: () => {
          this.queryCompleted.emit();
        },
      }, this.selectedKbId);
    } catch (e: any) {
      this.messages.update((list) =>
        list.map((m) => (m.id === assistantId ? { ...m, error: e?.message ?? 'Network error' } : m))
      );
    } finally {
      this.streaming.set(false);
    }
  }
}
