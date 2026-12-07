import { Component, EventEmitter, HostListener, OnInit, Output, inject, signal } from '@angular/core';
import { CommonModule } from '@angular/common';
import { DocumentDetail, DocumentItem, RagApiService } from '../../core/services/rag-api.service';
import { renderMarkdown } from '../../core/utils/markdown';

@Component({
  selector: 'app-document-manager',
  standalone: true,
  imports: [CommonModule],
  template: `
    <div class="page">
      <header class="page-header">
        <div>
          <h1>Document Ingestion Manager</h1>
          <p class="subtitle">Upload .txt, .md, .pdf, .docx, .csv, .html, code, or image files (.png, .jpg, .webp) for multimodal parsing &amp; hybrid indexing.</p>
        </div>
        <div class="header-actions">
          <button type="button" class="btn" (click)="reindex()" [disabled]="busy()">
            Re-index chunks
          </button>
          <label class="btn btn-primary upload-label" [class.disabled]="busy()">
            Upload document
            <input
              type="file"
              accept=".txt,.md,.markdown,.pdf,.docx,.csv,.html,.htm,.png,.jpg,.jpeg,.webp,.json,.yaml,.yml,.cpp,.hpp,.ts,.py"
              (change)="onFileSelected($event)"
              [disabled]="busy()"
              hidden
            />
          </label>
        </div>
      </header>

      @if (statusMsg()) {
        <div class="status-banner" [class.error]="isError()">{{ statusMsg() }}</div>
      }

      <div class="table-wrap">
        @if (documents().length === 0) {
          <div class="empty-box">
            <h2>No documents indexed</h2>
            <p>Upload a Markdown, PDF, DOCX, CSV, or image file above to populate the SQLite chunk store and HNSW vector index.</p>
          </div>
        } @else {
          <table class="data-table">
            <thead>
              <tr>
                <th>Filename</th>
                <th>Type</th>
                <th>Document ID</th>
                <th>Chunks</th>
                <th>Indexed</th>
                <th></th>
              </tr>
            </thead>
            <tbody>
              @for (doc of documents(); track doc.id) {
                <tr>
                  <td class="doc-name">{{ doc.filename }}</td>
                  <td><span class="mono type-badge">{{ doc.source_type || 'text' }}</span></td>
                  <td class="mono muted">{{ doc.id }}</td>
                  <td class="mono tabular">{{ doc.chunk_count }}</td>
                  <td class="mono muted">{{ doc.created_at }}</td>
                  <td class="actions-cell">
                    <div class="row-actions">
                      <button type="button" class="btn" (click)="viewDoc(doc)" [disabled]="loadingView()">
                        View
                      </button>
                      <button type="button" class="btn btn-danger" (click)="deleteDoc(doc)" [disabled]="busy()">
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
    .page {
      padding: 24px 32px;
      max-width: 1120px;
    }
    .page-header {
      display: flex;
      justify-content: space-between;
      align-items: flex-end;
      gap: 16px;
      padding-bottom: 18px;
      border-bottom: 1px solid var(--rule);
      margin-bottom: 20px;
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
      gap: 10px;
      align-items: center;
      flex-shrink: 0;
    }
    .header-actions .btn {
      white-space: nowrap;
    }
    .upload-label {
      cursor: pointer;
    }
    .upload-label.disabled {
      opacity: 0.55;
      pointer-events: none;
    }
    .status-banner {
      padding: 10px 14px;
      margin-bottom: 16px;
      border-radius: 4px;
      font-size: 13px;
      background: var(--verdigris-soft);
      border: 1px solid #99F6E4;
      color: var(--verdigris);
    }
    .status-banner.error {
      background: #FEF2F2;
      border-color: #FECACA;
      color: #991B1B;
    }
    .empty-box {
      padding: 28px;
      background: var(--surface);
      border: 1px solid var(--rule);
      border-radius: 4px;
    }
    .empty-box h2 {
      font-size: 16px;
      margin-bottom: 6px;
    }
    .empty-box p {
      font-size: 14px;
      color: var(--muted);
    }
    .table-wrap {
      overflow-x: auto;
    }
    .data-table {
      width: 100%;
      border-collapse: collapse;
      background: var(--surface);
      border: 1px solid var(--rule);
      font-size: 14px;
    }
    .data-table th, .data-table td {
      text-align: left;
      padding: 12px 14px;
      border-bottom: 1px solid var(--rule);
    }
    .data-table th {
      font-size: 12px;
      font-weight: 600;
      color: var(--muted);
      background: var(--paper);
    }
    .doc-name {
      font-weight: 500;
    }
    .type-badge {
      font-size: 12px;
      padding: 2px 7px;
      border-radius: 3px;
      background: var(--paper);
      border: 1px solid var(--rule);
      color: var(--ink);
    }
    .muted {
      color: var(--muted);
      font-size: 13px;
    }
    .actions-cell {
      text-align: right;
    }
    .row-actions {
      display: inline-flex;
      gap: 8px;
      align-items: center;
    }
    .viewer-backdrop {
      position: fixed;
      inset: 0;
      background: rgba(20, 33, 61, 0.45);
      display: flex;
      align-items: center;
      justify-content: center;
      padding: 24px;
      z-index: 1000;
    }
    .viewer-modal {
      width: min(940px, 100%);
      height: min(84vh, 820px);
      background: var(--surface);
      border: 1px solid var(--rule);
      border-radius: 8px;
      display: flex;
      flex-direction: column;
      overflow: hidden;
    }
    .viewer-header {
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 12px;
      padding: 16px 20px;
      border-bottom: 1px solid var(--rule);
      background: var(--paper);
      flex-shrink: 0;
    }
    .viewer-title-wrap {
      min-width: 0;
    }
    .viewer-title-wrap h2 {
      font-size: 16px;
      word-break: break-word;
    }
    .viewer-meta {
      display: flex;
      gap: 12px;
      font-size: 12px;
      color: var(--muted);
      margin-top: 3px;
    }
    .viewer-controls {
      display: flex;
      align-items: center;
      gap: 10px;
      flex-shrink: 0;
    }
    .tab-group {
      display: inline-flex;
      border: 1px solid var(--rule);
      border-radius: 4px;
      overflow: hidden;
      background: var(--surface);
    }
    .tab-btn {
      border: none;
      background: transparent;
      padding: 6px 11px;
      font-size: 13px;
      color: var(--muted);
      cursor: pointer;
    }
    .tab-btn.active {
      background: var(--cobalt-soft);
      color: var(--cobalt);
      font-weight: 500;
    }
    .viewer-body {
      flex: 1 1 0;
      min-height: 0;
      overflow-y: auto;
      padding: 20px 24px;
    }
    .formatted-doc {
      max-width: 78ch;
      font-size: 14px;
      line-height: 1.65;
    }
    .raw-doc {
      margin: 0;
      font-size: 12.5px;
      line-height: 1.55;
      white-space: pre-wrap;
      overflow-wrap: anywhere;
      color: var(--ink);
    }
    .chunks-list {
      display: flex;
      flex-direction: column;
      gap: 12px;
    }
    .chunk-card {
      border: 1px solid var(--rule);
      border-radius: 6px;
      background: var(--paper);
      overflow: hidden;
    }
    .chunk-card-head {
      padding: 6px 12px;
      font-size: 12px;
      font-weight: 600;
      color: var(--cobalt);
      border-bottom: 1px solid var(--rule);
      background: var(--surface);
    }
    .chunk-card-body {
      margin: 0;
      padding: 10px 12px;
      font-size: 12px;
      line-height: 1.5;
      white-space: pre-wrap;
      overflow-wrap: anywhere;
    }
  `]
})
export class DocumentManagerComponent implements OnInit {
  private api = inject(RagApiService);
  @Output() indexChanged = new EventEmitter<void>();

  documents = signal<DocumentItem[]>([]);
  busy = signal(false);
  loadingView = signal(false);
  viewingDoc = signal<DocumentDetail | null>(null);
  viewerMode = signal<'formatted' | 'raw' | 'chunks'>('formatted');
  statusMsg = signal('');
  isError = signal(false);

  ngOnInit(): void {
    this.refresh();
  }

  @HostListener('document:keydown.escape')
  onEscape(): void {
    if (this.viewingDoc()) this.closeViewer();
  }

  formatMarkdown(text: string): string {
    return renderMarkdown(text);
  }

  refresh(): void {
    this.api.listDocuments().subscribe({
      next: (docs) => this.documents.set(docs),
      error: (err) => this.setStatus(err?.error?.error ?? 'Failed to load documents', true),
    });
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

  onFileSelected(event: Event): void {
    const input = event.target as HTMLInputElement;
    const file = input.files?.[0];
    if (!file) return;
    input.value = '';

    this.busy.set(true);
    this.setStatus(`Uploading ${file.name} to async ingestion queue...`, false);
    this.api.uploadDocumentAsync(file).subscribe({
      next: (job) => {
        this.setStatus(`Processing ${file.name} (job ${job.job_id})...`, false);
        this.pollJob(job.job_id, file.name);
      },
      error: (err) => {
        this.busy.set(false);
        this.setStatus(err?.error?.error ?? 'Upload failed', true);
      },
    });
  }

  private pollJob(jobId: string, filename: string): void {
    const timer = setInterval(() => {
      this.api.getJobStatus(jobId).subscribe({
        next: (st) => {
          if (st.status === 'completed') {
            clearInterval(timer);
            this.busy.set(false);
            this.setStatus(`Indexed ${filename} (${st.chunk_count} chunks).`, false);
            this.refresh();
            this.indexChanged.emit();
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
        this.refresh();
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
        this.setStatus(`Re-indexed ${res.total_chunks} chunks.`, false);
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
