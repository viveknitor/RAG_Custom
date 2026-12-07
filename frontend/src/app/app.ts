import { Component, OnInit, inject, signal } from '@angular/core';
import { CommonModule } from '@angular/common';
import { HealthStatus, RagApiService } from './core/services/rag-api.service';
import { ChatContainerComponent } from './features/chat/chat-container.component';
import { KnowledgeBaseManagerComponent } from './features/knowledge-bases/knowledge-base-manager.component';
import { ObservabilityDashboardComponent } from './features/observability/observability-dashboard.component';

type WorkspaceTab = 'chat' | 'kbs' | 'observability';

@Component({
  selector: 'app-root',
  standalone: true,
  imports: [
    CommonModule,
    ChatContainerComponent,
    KnowledgeBaseManagerComponent,
    ObservabilityDashboardComponent,
  ],
  template: `
    <div class="workbench">
      <nav class="rail" aria-label="Workspace navigation">
        <div class="brand">
          <span class="brand-title">RAG Workbench</span>
          <span class="brand-sub mono">C++20 Drogon + HNSW</span>
        </div>

        <ul class="nav-list">
          <li>
            <button
              type="button"
              class="nav-btn"
              [class.active]="activeTab() === 'chat'"
              (click)="activeTab.set('chat')"
            >
              Chat &amp; Citations
            </button>
          </li>
          <li>
            <button
              type="button"
              class="nav-btn"
              [class.active]="activeTab() === 'kbs'"
              (click)="activeTab.set('kbs')"
            >
              Knowledge Bases
            </button>
          </li>
          <li>
            <button
              type="button"
              class="nav-btn"
              [class.active]="activeTab() === 'observability'"
              (click)="activeTab.set('observability')"
            >
              Observability &amp; Evals
            </button>
          </li>
        </ul>

        <div class="rail-footer">
          @if (health(); as h) {
            <div class="status-group">
              <div class="status-label">Active Models</div>
              <div class="status-value mono">{{ h.llm_model }}</div>
              <div class="status-value mono muted">{{ h.embed_model }}</div>
            </div>
            <div class="status-group">
              <div class="status-label">Index State</div>
              <div class="status-value mono tabular">{{ h.indexed_chunks }} chunks</div>
            </div>
          } @else {
            <div class="status-group">
              <div class="status-label">Server Status</div>
              <div class="status-value muted">{{ healthError() || 'Connecting...' }}</div>
            </div>
          }
        </div>
      </nav>

      <main class="stage">
        @switch (activeTab()) {
          @case ('chat') {
            <app-chat-container (queryCompleted)="refreshHealth()" />
          }
          @case ('kbs') {
            <app-knowledge-base-manager (indexChanged)="refreshHealth()" />
          }
          @case ('observability') {
            <app-observability-dashboard />
          }
        }
      </main>
    </div>
  `,
  styles: [`
    .workbench {
      display: grid;
      grid-template-columns: 220px minmax(0, 1fr);
      height: 100vh;
      width: 100vw;
      overflow: hidden;
    }
    .rail {
      display: flex;
      flex-direction: column;
      background: var(--surface);
      border-right: 1px solid var(--rule);
      padding: 20px 14px;
    }
    .brand {
      padding: 0 8px 18px;
      border-bottom: 1px solid var(--rule);
      margin-bottom: 16px;
    }
    .brand-title {
      display: block;
      font-weight: 600;
      font-size: 15px;
      color: var(--ink);
    }
    .brand-sub {
      display: block;
      font-size: 11px;
      color: var(--muted);
      margin-top: 2px;
    }
    .nav-list {
      list-style: none;
      margin: 0;
      padding: 0;
      display: flex;
      flex-direction: column;
      gap: 4px;
      flex: 1;
    }
    .nav-btn {
      width: 100%;
      text-align: left;
      padding: 9px 10px;
      border: 1px solid transparent;
      border-radius: 4px;
      background: transparent;
      color: var(--muted);
      font-size: 14px;
      font-weight: 500;
      cursor: pointer;
    }
    .nav-btn:hover {
      background: var(--paper);
      color: var(--ink);
    }
    .nav-btn.active {
      background: var(--cobalt-soft);
      color: var(--cobalt);
      border-color: #BFDBFE;
    }
    .rail-footer {
      padding: 14px 8px 0;
      border-top: 1px solid var(--rule);
      display: flex;
      flex-direction: column;
      gap: 12px;
    }
    .status-label {
      font-size: 11px;
      font-weight: 600;
      color: var(--muted);
      margin-bottom: 2px;
    }
    .status-value {
      font-size: 12px;
      color: var(--ink);
      word-break: break-word;
    }
    .status-value.muted {
      color: var(--muted);
    }
    .stage {
      height: 100%;
      min-height: 0;
      min-width: 0;
      overflow-y: auto;
      background: var(--paper);
    }
    @media (max-width: 760px) {
      .workbench {
        grid-template-columns: 1fr;
        grid-template-rows: auto 1fr;
      }
      .rail {
        border-right: none;
        border-bottom: 1px solid var(--rule);
        padding: 12px 16px;
      }
      .nav-list {
        flex-direction: row;
        flex-wrap: wrap;
      }
      .nav-btn {
        width: auto;
      }
      .rail-footer {
        display: none;
      }
    }
  `]
})
export class App implements OnInit {
  private api = inject(RagApiService);

  activeTab = signal<WorkspaceTab>('chat');
  health = signal<HealthStatus | null>(null);
  healthError = signal('');

  ngOnInit(): void {
    this.refreshHealth();
  }

  refreshHealth(): void {
    this.api.getHealth().subscribe({
      next: (h) => {
        this.health.set(h);
        this.healthError.set('');
      },
      error: () => {
        this.healthError.set('Backend offline (:8080)');
      },
    });
  }
}
