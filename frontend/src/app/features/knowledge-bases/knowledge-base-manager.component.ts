import { Component, EventEmitter, HostListener, OnInit, Output, inject, signal } from '@angular/core';
import { CommonModule } from '@angular/common';
import { FormsModule } from '@angular/forms';
import {
  DocumentDetail,
  DocumentItem,
  KBBuildConfig,
  KBBudgetPlan,
  KBSourceEvaluation,
  KnowledgeBaseDetail,
  KnowledgeBaseItem,
  RagApiService,
} from '../../core/services/rag-api.service';
import { renderMarkdown } from '../../core/utils/markdown';

@Component({
  selector: 'app-knowledge-base-manager',
  standalone: true,
  imports: [CommonModule, FormsModule],
  template: `
    <div class="kb-workbench">
      <aside class="kb-sidebar" aria-label="Knowledge base list">
        <div class="sidebar-head">
          <div>
            <h1>Knowledge Bases</h1>
            <p class="side-sub">Isolated RAG collections</p>
          </div>
          <button type="button" class="btn btn-primary btn-sm" (click)="toggleCreateForm()" [disabled]="busy() || buildingKb()">
            {{ showCreateForm() ? 'Cancel' : '+ New KB' }}
          </button>
        </div>

        @if (showCreateForm()) {
          <form class="create-kb-form" (ngSubmit)="createKb()">
            <label class="field">
              <span>Name</span>
              <input
                type="text"
                [(ngModel)]="newKbName"
                name="newKbName"
                placeholder="e.g. C++20 HNSW Architecture"
                required
              />
            </label>
            <label class="field">
              <span>Topic focus (optional)</span>
              <input
                type="text"
                [(ngModel)]="newKbTopic"
                name="newKbTopic"
                placeholder="e.g. vector search, FTS5, chunking"
              />
            </label>
            <button type="submit" class="btn btn-primary btn-sm" [disabled]="!newKbName.trim() || busy()">
              Create Knowledge Base
            </button>
          </form>
        }

        <ul class="kb-list">
          @for (kb of knowledgeBases(); track kb.id) {
            <li>
              <button
                type="button"
                class="kb-item"
                [class.active]="selectedKbId() === kb.id"
                (click)="selectKb(kb.id)"
              >
                <div class="kb-item-title">{{ kb.name }}</div>
                @if (kb.topic_focus) {
                  <div class="kb-item-topic">{{ kb.topic_focus }}</div>
                }
                <div class="kb-item-stats mono">
                  <span>{{ kb.doc_count }} docs</span>
                  <span>·</span>
                  <span>{{ kb.chunk_count }} chunks</span>
                </div>
              </button>
            </li>
          }
        </ul>
      </aside>

      <section class="kb-stage">
        @if (selectedKb(); as kb) {
          <header class="stage-header">
            <div class="stage-title">
              <h2>{{ kb.name }}</h2>
              <p class="subtitle">
                {{ kb.topic_focus || kb.description || 'Upload local files or run the AI web gatherer to populate this Knowledge Base.' }}
              </p>
            </div>
            <div class="header-actions">
              <button
                type="button"
                class="btn btn-primary"
                (click)="toggleBuilder()"
                [disabled]="busy()"
              >
                {{ showBuilder() ? 'Hide web builder' : 'Gather from web / URLs' }}
              </button>
              <label class="btn upload-label" [class.disabled]="busy() || buildingKb()">
                Upload files
                <input
                  type="file"
                  multiple
                  accept=".txt,.md,.markdown,.pdf,.docx,.csv,.html,.htm,.png,.jpg,.jpeg,.webp,.json,.yaml,.yml,.cpp,.hpp,.ts,.py"
                  (change)="onFilesSelected($event)"
                  [disabled]="busy() || buildingKb()"
                  hidden
                />
              </label>
              <button type="button" class="btn" (click)="reindex()" [disabled]="busy() || buildingKb()">
                Re-index
              </button>
              @if (kb.id !== 'kb_default') {
                @if (confirmDeleteKb()) {
                  <button type="button" class="btn btn-danger" (click)="deleteSelectedKb()" [disabled]="busy() || buildingKb()">
                    Confirm delete
                  </button>
                  <button type="button" class="btn" (click)="confirmDeleteKb.set(false)">Cancel</button>
                } @else {
                  <button type="button" class="btn btn-danger" (click)="confirmDeleteKb.set(true)" [disabled]="busy() || buildingKb()">
                    Delete KB
                  </button>
                }
              }
            </div>
          </header>

          @if (statusMsg()) {
            <div class="status-banner" [class.error]="isError()">{{ statusMsg() }}</div>
          }

          @if (kb.overview_md) {
            <section class="overview-card">
              <div class="overview-head">
                <span class="overview-title">Knowledge Base Overview</span>
                <button type="button" class="btn btn-sm" (click)="showOverview.set(!showOverview())">
                  {{ showOverview() ? 'Collapse' : 'Show overview' }}
                </button>
              </div>
              @if (showOverview()) {
                <div class="overview-body md-body" [innerHTML]="formatMarkdown(kb.overview_md)"></div>
              }
            </section>
          }

          @if (showBuilder()) {
            <section class="builder-card">
              <div class="section-head">
                <div>
                  <h3>AI Knowledge Base Builder</h3>
                  <p class="hint">KBPlannerAgent → WebGathererAgent + Multimodal Extractors → SourceCuratorAgent → KBIndexer.</p>
                </div>
                <button type="button" class="btn btn-primary" (click)="runKbBuild()" [disabled]="buildingKb()">
                  {{ buildingKb() ? 'Gathering & indexing...' : 'Build into "' + kb.name + '"' }}
                </button>
              </div>

              <div class="builder-grid">
                <label class="field">
                  <span>Source Mode</span>
                  <select [(ngModel)]="buildConfig.source_mode" [disabled]="buildingKb()">
                    <option value="web_research">Web Search + Seed URLs</option>
                    <option value="urls_only">Direct Seed URLs Only</option>
                  </select>
                </label>

                <label class="field">
                  <span>Domain Focus</span>
                  <select [(ngModel)]="buildConfig.domain" [disabled]="buildingKb()">
                    <option value="technical">Technical / Engineering</option>
                    <option value="architecture">System Architecture</option>
                    <option value="general">General Reference</option>
                    <option value="custom">Custom Instructions</option>
                  </select>
                </label>

                <label class="field">
                  <span>Research Depth</span>
                  <select [(ngModel)]="buildConfig.depth" [disabled]="buildingKb() || buildConfig.source_mode === 'urls_only'">
                    <option value="quick">Quick (up to 5 sources)</option>
                    <option value="standard">Standard (up to 10 sources)</option>
                    <option value="deep">Deep (up to 18 sources)</option>
                  </select>
                </label>

                <label class="field field-wide">
                  <span>Topic Focus</span>
                  <input
                    type="text"
                    [(ngModel)]="buildConfig.topic_focus"
                    [disabled]="buildingKb()"
                    placeholder="e.g. C++20 HNSW vector indexing, hybrid BM25 RRF retrieval, and reranking"
                  />
                </label>

                <label class="field field-wide">
                  <span>Seed URLs (optional, one per line)</span>
                  <textarea
                    rows="3"
                    [(ngModel)]="seedUrlsText"
                    [disabled]="buildingKb()"
                    placeholder="https://example.com/docs/architecture&#10;https://example.com/spec.pdf"
                  ></textarea>
                </label>

                <label class="field">
                  <span>Include Domains (optional, comma-separated)</span>
                  <input
                    type="text"
                    [(ngModel)]="includeDomainsText"
                    [disabled]="buildingKb()"
                    placeholder="e.g. cppreference.com, github.com"
                  />
                </label>

                <label class="field">
                  <span>Exclude Domains (optional, comma-separated)</span>
                  <input
                    type="text"
                    [(ngModel)]="excludeDomainsText"
                    [disabled]="buildingKb()"
                    placeholder="e.g. pinterest.com, reddit.com"
                  />
                </label>

                <label class="field">
                  <span>Max Sources (0 = auto by depth)</span>
                  <input type="number" min="0" max="30" [(ngModel)]="buildConfig.max_sources" [disabled]="buildingKb()" />
                </label>

                @if (buildConfig.domain === 'custom' || buildConfig.custom_instructions) {
                  <label class="field field-wide">
                    <span>Custom Instructions</span>
                    <input
                      type="text"
                      [(ngModel)]="buildConfig.custom_instructions"
                      [disabled]="buildingKb()"
                      placeholder="Optional constraints, inclusion criteria, or target depth"
                    />
                  </label>
                }

                <div class="field-checks field-wide">
                  <label class="check-item">
                    <input type="checkbox" [(ngModel)]="buildConfig.strict_relevance_filter" [disabled]="buildingKb()" />
                    <span>Filter boilerplate &amp; off-topic pages via SourceCuratorAgent (min relevance 60%)</span>
                  </label>
                  <label class="check-item">
                    <input type="checkbox" [(ngModel)]="buildConfig.generate_overview" [disabled]="buildingKb()" />
                    <span>Synthesize Knowledge Base overview summary</span>
                  </label>
                </div>
              </div>

              @if (buildError()) {
                <div class="status-banner error" style="margin-top: 12px">{{ buildError() }}</div>
              }
              @if (buildDoneMsg()) {
                <div class="status-banner" style="margin-top: 12px">{{ buildDoneMsg() }}</div>
              }

              @if (kbPlan(); as plan) {
                <div class="plan-strip mono">
                  <span>Max sources: {{ plan.max_sources }}</span>
                  @if (plan.web_query_count > 0) {
                    <span>Queries: {{ plan.web_query_count }}</span>
                  }
                  @if (plan.seed_url_count > 0) {
                    <span>Seed URLs: {{ plan.seed_url_count }}</span>
                  }
                  @if (plan.subtopics.length > 0) {
                    <span>Subtopics: {{ plan.subtopics.join(' | ') }}</span>
                  }
                </div>
              }

              @if (evaluatedSources().length > 0) {
                <div class="eval-sources-list">
                  @for (src of evaluatedSources(); track src.url + $index) {
                    <div class="eval-source-row" [class.rejected]="!src.accepted">
                      <div class="eval-source-top">
                        <span class="badge mono" [class.rejected-badge]="!src.accepted">
                          {{ src.accepted ? 'Accepted' : 'Filtered: ' + src.quality }}
                        </span>
                        <span class="mono muted">{{ (src.relevance * 100).toFixed(0) }}% rel · {{ src.source_type }} · {{ src.chars }} chars</span>
                        <a [href]="src.url" target="_blank" rel="noopener" class="eval-source-title">{{ src.title }}</a>
                      </div>
                      @if (src.summary) {
                        <div class="eval-source-summary">{{ src.summary }}</div>
                      }
                    </div>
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
          }

          <div class="table-wrap">
            @if (kb.documents.length === 0) {
              <div class="empty-box">
                <h3>No documents in this Knowledge Base</h3>
                <p>Click <strong>Gather from web / URLs</strong> to research and curate sources automatically, or upload local files (.pdf, .docx, .md, .csv, .html, images).</p>
              </div>
            } @else {
              <table class="data-table">
                <thead>
                  <tr>
                    <th>Document</th>
                    <th>Format</th>
                    <th>Origin</th>
                    <th>Chunks</th>
                    <th>Indexed</th>
                    <th></th>
                  </tr>
                </thead>
                <tbody>
                  @for (doc of kb.documents; track doc.id) {
                    <tr>
                      <td class="doc-name">
                        <div>{{ doc.filename }}</div>
                        <div class="mono muted doc-id-sub">{{ doc.id }}</div>
                      </td>
                      <td><span class="mono type-badge">{{ doc.source_type || 'text' }}</span></td>
                      <td>
                        @if (doc.source_url) {
                          <a [href]="doc.source_url" target="_blank" rel="noopener" class="source-link" [title]="doc.source_url">
                            web source
                          </a>
                        } @else {
                          <span class="muted">upload</span>
                        }
                      </td>
                      <td class="mono tabular">{{ doc.chunk_count }}</td>
                      <td class="mono muted">{{ doc.created_at }}</td>
                      <td class="actions-cell">
                        <div class="row-actions">
                          <button type="button" class="btn" (click)="viewDoc(doc)" [disabled]="loadingView()">
                            View
                          </button>
                          <button type="button" class="btn btn-danger" (click)="deleteDoc(doc)" [disabled]="busy() || buildingKb()">
                            Delete
                          </button>
                        </div>
                      </td>
                    </tr>
                  }
                </tbody>
              </table>
            }
          </div>
        } @else {
          <div class="empty-box">
            <h2>Select or create a Knowledge Base</h2>
            <p>Knowledge Bases organize documents and web sources for scoped RAG chat and evaluation.</p>
          </div>
        }
      </section>
    </div>

    @if (viewingDoc(); as doc) {
      <div class="viewer-backdrop" (click)="closeViewer()">
        <div class="viewer-modal" role="dialog" aria-modal="true" [attr.aria-label]="doc.filename" (click)="$event.stopPropagation()">
          <header class="viewer-header">
            <div class="viewer-title-wrap">
              <h2>{{ doc.filename }}</h2>
              <div class="viewer-meta mono">
                <span>{{ doc.id }}</span>
                <span>{{ doc.source_type || 'text' }}</span>
                <span>{{ doc.chunk_count }} chunks</span>
                @if (doc.source_url) {
                  <a [href]="doc.source_url" target="_blank" rel="noopener" class="source-link">{{ doc.source_url }}</a>
                }
              </div>
            </div>
            <div class="viewer-controls">
              <div class="tab-group" role="tablist">
                <button type="button" class="tab-btn" [class.active]="viewerMode() === 'formatted'" (click)="viewerMode.set('formatted')">
                  Formatted
                </button>
                <button type="button" class="tab-btn" [class.active]="viewerMode() === 'raw'" (click)="viewerMode.set('raw')">
                  Raw
                </button>
                <button type="button" class="tab-btn" [class.active]="viewerMode() === 'chunks'" (click)="viewerMode.set('chunks')">
                  Chunks ({{ doc.chunks.length }})
                </button>
              </div>
              <button type="button" class="btn" (click)="closeViewer()">Close</button>
            </div>
          </header>

          <div class="viewer-body">
            @if (viewerMode() === 'formatted') {
              <div class="formatted-doc md-body" [innerHTML]="formatMarkdown(doc.content)"></div>
            } @else if (viewerMode() === 'raw') {
              <pre class="raw-doc mono">{{ doc.content }}</pre>
            } @else {
              <div class="chunks-list">
                @for (ch of doc.chunks; track ch.id) {
                  <div class="chunk-card">
                    <div class="chunk-card-head mono">Chunk #{{ ch.chunk_index }} · ID {{ ch.id }}</div>
                    <pre class="chunk-card-body mono">{{ ch.content }}</pre>
                  </div>
                }
              </div>
            }
          </div>
        </div>
      </div>
    }
  `,
  styles: [`
    :host {
      display: block;
      height: 100%;
    }
    .kb-workbench {
      display: grid;
      grid-template-columns: 270px minmax(0, 1fr);
      min-height: 100%;
    }
    .kb-sidebar {
      background: var(--surface);
      border-right: 1px solid var(--rule);
      padding: 20px 14px;
      display: flex;
      flex-direction: column;
      gap: 14px;
    }
    .sidebar-head {
      display: flex;
      justify-content: space-between;
      align-items: flex-start;
      gap: 8px;
    }
    .sidebar-head h1 {
      font-size: 16px;
    }
    .side-sub {
      font-size: 12px;
      color: var(--muted);
    }
    .create-kb-form {
      display: flex;
      flex-direction: column;
      gap: 10px;
      padding: 12px;
      background: var(--paper);
      border: 1px solid var(--rule);
      border-radius: 6px;
    }
    .kb-list {
      list-style: none;
      margin: 0;
      padding: 0;
      display: flex;
      flex-direction: column;
      gap: 6px;
    }
    .kb-item {
      width: 100%;
      text-align: left;
      padding: 10px 11px;
      background: transparent;
      border: 1px solid transparent;
      border-radius: 5px;
      cursor: pointer;
      display: flex;
      flex-direction: column;
      gap: 3px;
    }
    .kb-item:hover {
      background: var(--paper);
      border-color: var(--rule);
    }
    .kb-item.active {
      background: var(--cobalt-soft);
      border-color: #BFDBFE;
    }
    .kb-item-title {
      font-size: 13.5px;
      font-weight: 600;
      color: var(--ink);
    }
    .kb-item.active .kb-item-title {
      color: var(--cobalt);
    }
    .kb-item-topic {
      font-size: 12px;
      color: var(--muted);
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
    }
    .kb-item-stats {
      display: flex;
      gap: 6px;
      font-size: 11px;
      color: var(--muted);
    }
    .kb-stage {
      padding: 24px 32px;
      max-width: 1120px;
      min-width: 0;
    }
    .stage-header {
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: flex-end;
      gap: 14px 16px;
      padding-bottom: 16px;
      border-bottom: 1px solid var(--rule);
      margin-bottom: 18px;
    }
    .stage-title {
      min-width: 0;
      flex: 1 1 260px;
    }
    .stage-title h2 {
      font-size: 19px;
    }
    .subtitle {
      font-size: 13px;
      color: var(--muted);
      margin-top: 3px;
    }
    .header-actions {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      align-items: center;
    }
    .upload-label {
      cursor: pointer;
    }
    .upload-label.disabled {
      opacity: 0.55;
      pointer-events: none;
    }
    .overview-card {
      background: var(--surface);
      border: 1px solid var(--rule);
      border-radius: 6px;
      padding: 12px 16px;
      margin-bottom: 18px;
    }
    .overview-head {
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 10px;
    }
    .overview-title {
      font-size: 13.5px;
      font-weight: 600;
      color: var(--ink);
    }
    .overview-body {
      margin-top: 12px;
      padding-top: 12px;
      border-top: 1px solid var(--rule);
      font-size: 13.5px;
      max-width: 78ch;
    }
    .section-head {
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 12px;
      margin-bottom: 16px;
    }
    .section-head h3 {
      font-size: 15px;
      margin-bottom: 2px;
    }
    .hint {
      font-size: 12.5px;
      color: var(--muted);
    }
    .plan-strip {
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
    .eval-sources-list {
      margin-top: 12px;
      display: flex;
      flex-direction: column;
      gap: 8px;
      max-height: 240px;
      overflow-y: auto;
    }
    .eval-source-row {
      padding: 9px 12px;
      background: var(--paper);
      border: 1px solid var(--rule);
      border-left: 3px solid var(--verdigris);
      border-radius: 4px;
      font-size: 12.5px;
    }
    .eval-source-row.rejected {
      border-left-color: var(--amber);
      opacity: 0.82;
    }
    .eval-source-top {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 8px;
    }
    .eval-source-title {
      color: var(--cobalt);
      font-weight: 500;
      text-decoration: none;
    }
    .eval-source-title:hover {
      text-decoration: underline;
    }
    .eval-source-summary {
      margin-top: 4px;
      color: var(--muted);
      font-size: 12px;
    }
    .badge {
      padding: 2px 7px;
      border-radius: 3px;
      font-size: 11px;
      background: var(--verdigris-soft);
      color: var(--verdigris);
      border: 1px solid #99F6E4;
    }
    .badge.rejected-badge {
      background: var(--amber-soft);
      color: var(--amber);
      border-color: #FDE68A;
    }
    .doc-name {
      font-weight: 500;
    }
    .doc-id-sub {
      font-size: 11px;
      margin-top: 2px;
    }
    .type-badge {
      font-size: 12px;
      padding: 2px 7px;
      border-radius: 3px;
      background: var(--paper);
      border: 1px solid var(--rule);
      color: var(--ink);
    }
    .source-link {
      color: var(--cobalt);
      text-decoration: none;
      font-size: 12.5px;
    }
    .source-link:hover {
      text-decoration: underline;
    }
    .muted {
      color: var(--muted);
      font-size: 12.5px;
    }
    .actions-cell {
      text-align: right;
    }
    .row-actions {
      display: inline-flex;
      gap: 8px;
      align-items: center;
    }
    @media (max-width: 900px) {
      .kb-workbench {
        grid-template-columns: 1fr;
      }
      .kb-sidebar {
        border-right: none;
        border-bottom: 1px solid var(--rule);
      }
    }
  `]
})
export class KnowledgeBaseManagerComponent implements OnInit {
  private api = inject(RagApiService);
  @Output() indexChanged = new EventEmitter<void>();

  knowledgeBases = signal<KnowledgeBaseItem[]>([]);
  selectedKbId = signal<string>('kb_default');
  selectedKb = signal<KnowledgeBaseDetail | null>(null);

  busy = signal(false);
  loadingView = signal(false);
  viewingDoc = signal<DocumentDetail | null>(null);
  viewerMode = signal<'formatted' | 'raw' | 'chunks'>('formatted');
  statusMsg = signal('');
  isError = signal(false);

  showCreateForm = signal(false);
  newKbName = '';
  newKbTopic = '';
  confirmDeleteKb = signal(false);
  showOverview = signal(false);

  showBuilder = signal(false);
  buildingKb = signal(false);
  buildError = signal('');
  buildDoneMsg = signal('');
  kbPlan = signal<KBBudgetPlan | null>(null);
  evaluatedSources = signal<KBSourceEvaluation[]>([]);
  agentLogs = signal<{ agent: string; detail: string }[]>([]);

  seedUrlsText = '';
  includeDomainsText = '';
  excludeDomainsText = '';

  buildConfig: KBBuildConfig = {
    kb_id: 'kb_default',
    kb_name: '',
    source_mode: 'web_research',
    domain: 'technical',
    depth: 'standard',
    topic_focus: '',
    custom_instructions: '',
    seed_urls: [],
    include_domains: [],
    exclude_domains: [],
    max_sources: 0,
    min_relevance_score: 0.6,
    strict_relevance_filter: true,
    generate_overview: true,
  };

  ngOnInit(): void {
    this.refreshKbs();
  }

  @HostListener('document:keydown.escape')
  onEscape(): void {
    if (this.viewingDoc()) this.closeViewer();
  }

  formatMarkdown(text: string): string {
    return renderMarkdown(text);
  }

  refreshKbs(preferredId?: string): void {
    this.api.listKnowledgeBases().subscribe({
      next: (kbs) => {
        this.knowledgeBases.set(kbs);
        if (kbs.length === 0) {
          this.selectedKb.set(null);
          return;
        }
        const target =
          preferredId && kbs.some((k) => k.id === preferredId)
            ? preferredId
            : kbs.some((k) => k.id === this.selectedKbId())
              ? this.selectedKbId()
              : kbs[0].id;
        this.selectKb(target);
      },
      error: (err) => this.setStatus(err?.error?.error ?? 'Failed to load Knowledge Bases', true),
    });
  }

  selectKb(kbId: string): void {
    this.selectedKbId.set(kbId);
    this.confirmDeleteKb.set(false);
    this.api.getKnowledgeBase(kbId).subscribe({
      next: (detail) => {
        this.selectedKb.set(detail);
        this.buildConfig.kb_id = detail.id;
        this.buildConfig.kb_name = detail.name;
        if (detail.topic_focus) {
          this.buildConfig.topic_focus = detail.topic_focus;
        }
      },
      error: (err) => this.setStatus(err?.error?.error ?? 'Failed to load Knowledge Base', true),
    });
  }

  toggleCreateForm(): void {
    this.showCreateForm.set(!this.showCreateForm());
  }

  toggleBuilder(): void {
    const next = !this.showBuilder();
    this.showBuilder.set(next);
    const kb = this.selectedKb();
    if (next && kb && !this.buildConfig.topic_focus) {
      this.buildConfig.topic_focus = kb.topic_focus || kb.name;
    }
  }

  createKb(): void {
    const name = this.newKbName.trim();
    if (!name || this.busy()) return;
    this.busy.set(true);
    this.api.createKnowledgeBase({ name, topic_focus: this.newKbTopic.trim() }).subscribe({
      next: (created) => {
        this.busy.set(false);
        this.newKbName = '';
        this.newKbTopic = '';
        this.showCreateForm.set(false);
        this.showBuilder.set(true);
        this.buildConfig.topic_focus = created.topic_focus || created.name;
        this.setStatus(`Created Knowledge Base "${created.name}".`, false);
        this.refreshKbs(created.id);
      },
      error: (err) => {
        this.busy.set(false);
        this.setStatus(err?.error?.error ?? 'Failed to create Knowledge Base', true);
      },
    });
  }

  deleteSelectedKb(): void {
    const kb = this.selectedKb();
    if (!kb || kb.id === 'kb_default' || this.busy()) return;
    this.busy.set(true);
    this.api.deleteKnowledgeBase(kb.id).subscribe({
      next: () => {
        this.busy.set(false);
        this.confirmDeleteKb.set(false);
        this.setStatus(`Deleted Knowledge Base "${kb.name}".`, false);
        this.refreshKbs('kb_default');
        this.indexChanged.emit();
      },
      error: (err) => {
        this.busy.set(false);
        this.setStatus(err?.error?.error ?? 'Failed to delete Knowledge Base', true);
      },
    });
  }

  private parseLines(raw: string): string[] {
    return raw
      .split(/\r?\n/)
      .map((s) => s.trim())
      .filter((s) => s.length > 0);
  }

  private parseCsvList(raw: string): string[] {
    return raw
      .split(',')
      .map((s) => s.trim())
      .filter((s) => s.length > 0);
  }

  async runKbBuild(): Promise<void> {
    const kb = this.selectedKb();
    if (!kb || this.buildingKb()) return;

    this.buildingKb.set(true);
    this.buildError.set('');
    this.buildDoneMsg.set('');
    this.kbPlan.set(null);
    this.evaluatedSources.set([]);
    this.agentLogs.set([]);

    const payload: KBBuildConfig = {
      ...this.buildConfig,
      kb_id: kb.id,
      kb_name: kb.name,
      seed_urls: this.parseLines(this.seedUrlsText),
      include_domains: this.parseCsvList(this.includeDomainsText),
      exclude_domains: this.parseCsvList(this.excludeDomainsText),
    };

    try {
      await this.api.buildKnowledgeBaseStream(payload, {
        onPlan: (plan) => this.kbPlan.set(plan),
        onStep: (agent, detail) => {
          this.agentLogs.update((logs) => [...logs, { agent, detail }]);
        },
        onSourceEvaluated: (ev) => {
          this.evaluatedSources.update((list) => [...list, ev]);
        },
        onSourceIndexed: (item) => {
          this.agentLogs.update((logs) => [
            ...logs,
            { agent: 'KBIndexer', detail: `Indexed ${item.filename} (${item.chunk_count} chunks)` },
          ]);
        },
        onDone: (res) => {
          this.buildDoneMsg.set(
            `Indexed ${res.indexed_docs} curated source(s) (${res.total_chunks} chunks) into "${res.kb_name}".`
          );
          if (res.overview_md) this.showOverview.set(true);
          this.refreshKbs(res.kb_id);
          this.indexChanged.emit();
        },
        onError: (msg) => this.buildError.set(msg),
      });
    } catch (e: any) {
      this.buildError.set(e?.message ?? 'Knowledge Base build failed');
    } finally {
      this.buildingKb.set(false);
    }
  }

  viewDoc(doc: DocumentItem): void {
    this.loadingView.set(true);
    this.api.getDocument(doc.id).subscribe({
      next: (detail) => {
        this.loadingView.set(false);
        this.viewerMode.set('formatted');
        this.viewingDoc.set(detail);
      },
      error: (err) => {
        this.loadingView.set(false);
        this.setStatus(err?.error?.error ?? 'Failed to load document content', true);
      },
    });
  }

  closeViewer(): void {
    this.viewingDoc.set(null);
  }

  onFilesSelected(event: Event): void {
    const input = event.target as HTMLInputElement;
    const files = Array.from(input.files ?? []);
    if (files.length === 0) return;
    input.value = '';

    const kbId = this.selectedKbId() || 'kb_default';
    this.busy.set(true);
    this.uploadSequential(files, 0, kbId, 0);
  }

  private uploadSequential(files: File[], idx: number, kbId: string, totalChunks: number): void {
    if (idx >= files.length) {
      this.busy.set(false);
      this.setStatus(`Indexed ${files.length} file(s) (${totalChunks} chunks).`, false);
      this.refreshKbs(kbId);
      this.indexChanged.emit();
      return;
    }
    const file = files[idx];
    this.setStatus(`Uploading ${file.name} (${idx + 1}/${files.length})...`, false);
    this.api.uploadDocumentAsync(file, kbId).subscribe({
      next: (job) => {
        this.pollJob(job.job_id, file.name, (chunks) => {
          this.uploadSequential(files, idx + 1, kbId, totalChunks + chunks);
        });
      },
      error: (err) => {
        this.busy.set(false);
        this.setStatus(err?.error?.error ?? `Upload failed for ${file.name}`, true);
      },
    });
  }

  private pollJob(jobId: string, filename: string, onSuccess: (chunks: number) => void): void {
    const timer = setInterval(() => {
      this.api.getJobStatus(jobId).subscribe({
        next: (st) => {
          if (st.status === 'completed') {
            clearInterval(timer);
            onSuccess(st.chunk_count);
          } else if (st.status === 'failed') {
            clearInterval(timer);
            this.busy.set(false);
            this.setStatus(st.error || `Ingestion failed for ${filename}`, true);
          }
        },
        error: () => {
          clearInterval(timer);
          this.busy.set(false);
          this.setStatus(`Lost connection while polling job ${jobId}`, true);
        },
      });
    }, 1500);
  }

  deleteDoc(doc: DocumentItem): void {
    this.busy.set(true);
    this.api.deleteDocument(doc.id).subscribe({
      next: () => {
        this.busy.set(false);
        this.setStatus(`Deleted ${doc.filename}.`, false);
        this.refreshKbs(this.selectedKbId());
        this.indexChanged.emit();
      },
      error: (err) => {
        this.busy.set(false);
        this.setStatus(err?.error?.error ?? 'Delete failed', true);
      },
    });
  }

  reindex(): void {
    this.busy.set(true);
    this.setStatus('Re-indexing all stored chunks...', false);
    this.api.reindexDocuments().subscribe({
      next: (res) => {
        this.busy.set(false);
        this.setStatus(`Re-indexed ${res.total_chunks} chunks across all Knowledge Bases.`, false);
        this.indexChanged.emit();
      },
      error: (err) => {
        this.busy.set(false);
        this.setStatus(err?.error?.error ?? 'Re-index failed', true);
      },
    });
  }

  private setStatus(msg: string, err: boolean): void {
    this.statusMsg.set(msg);
    this.isError.set(err);
  }
}
