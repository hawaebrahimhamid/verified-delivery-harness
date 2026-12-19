# Harness Design

## 1. End-to-End Architecture

```text
Sim Hours Relay
   │  (endpoint_inbox_next -> endpoint_inbox_ack -> dispatch -> endpoint_reply)
   ▼
app/relay.py (RelayWorker / RelayDispatcher)
   ├── call: describe, submit_order, order_status, deliver ──► app/handlers.py
   ├── health ────────────────────────────────────────────────► default_health_handler
   └── webhook / probe ───────────────────────────────────────► fail-closed (unconfigured in main)
                                                                [HTTP ASGI route: app/main.py POST /webhooks/{order_id}]
app/handlers.py:submit_order
   ├─ persists order metadata (stripping tokens/secrets) ─────► app/order_store.py (SQLite WAL)
   ├─ stores RAM credentials (factory_token/app_token/whsec) ─► app/services/runtime_state.py
   └─ wakes supervisor ───────────────────────────────────────► app/services/runtime_supervisor.py

RuntimeSupervisor -> OrderOrchestrator (app/services/order_orchestrator.py)
   ├─ 1. Discovery: WorldDiscoveryBridge -> MoldSynthesizer ───► app/services/world_discovery.py + mold_synthesizer.py
   ├─ 2. Repo setup: RepositoryManager ───────────────────────► app/services/repo_manager.py
   ├─ 3. Build loop: Builder (analyse/plan/implement/evaluate) ► app/services/builder.py + stage_executor.py
   ├─ 4. Release gate: SubprocessTestRunner + LocalDeployer ──► app/services/test_runner.py + release_manager.py
   └─ 5. Publish: mark_build_complete / report_change_live ───► app/services/halden_trail.py -> store.promote_release

app/handlers.py:deliver
   └─ live_release -> DomainToolGatewayDeliveryDispatcher ────► app/services/delivery_channel.py + model_delivery.py
      └─ role="app" DomainToolGateway -> World MCP ───────────► app/services/domain_gateway.py + world_mcp.py
```

## 2. Where Checks and Enforcement Gates Live

Policy validation and execution gates are strictly separated from model generation:

| Check / Gate | Module | What It Enforces |
|---|---|---|
| **Contract & Payload Validation** | `app/contract.py`, `app/handlers.py`, `app/relay.py` | Enforces required Factory tools, JSON safety, `deliver` status allowlist (`handled`/`deferred`/`rejected`), 2,000-char summary cap, 64 KiB Relay reply limit, XOR `output`/`error`, and single-poller file locks (`app/main.py`). |
| **Discovery & Mold Schema Gate** | `app/policies/product_mold.py`, `app/services/discovery.py`, `app/services/mold_synthesizer.py` | Enforces atomic SQLite 60-question budget per order, max 500-char question length, valid persona IDs from `view().people`, untrusted framing (`<UNTRUSTED_*>`), grounding `services` against discovered catalogs, and requiring `completeness_status == "ready_for_build"` with zero open blocking questions before build. |
| **Stage Routing & Build Ledger Checks** | `app/policies/model_router.py`, `app/policies/build_ledger.py`, `app/services/builder.py`, `app/services/stage_executor.py` | Enforces strict stage order (`analyse` -> `plan` -> `implement` -> `evaluate`), integer tokens, finite non-negative cost, SHA format, safe relative paths (`_validate_safe_stage_files`, blocking traversal/absolute/`.git`/NUL bytes), and non-empty `files` output for `implement`. |
| **Workspace & Git Isolation** | `app/services/repo_manager.py`, `app/services/runtime_bootstrap.py` | Rejects path traversal, drive-relative paths, symlinks escaping `repos_root`, `.git` writes, or overlap with `harness_root`; creates an isolated Git repo per product and captures real 40-char HEAD SHAs without touching parent repos. |
| **Subprocess Verification & Release Gate** | `app/services/test_runner.py`, `app/services/release_manager.py`, `app/policies/release.py`, `app/services/local_deployer.py` | Strips `SIMHOURS_*` and secret env vars before running `pytest` inside the product repo (`SubprocessTestRunner`); `ReleaseManager` requires `evaluate` outcome `passed`/`succeeded`/`completed`, passing verification tests, matching real Git commit SHAs in the product repo, `publication_pending` persistence before calling `mark_build_complete`/`report_change_live`, and atomic promotion to live. |
| **Runtime Tool & Budget Isolation** | `app/services/domain_gateway.py`, `app/services/world_mcp.py`, `app/services/model_delivery.py`, `app/services/runtime_state.py` | Enforces role separation (`factory` vs. `app`), blocks `FACTORY_ONLY_TOOLS` on app clients, validates tool args against discovered `input_schema`, enforces `BudgetTracker` USD ceilings, and redacts credentials across logs/exceptions. |
| **Webhook Cryptographic Gate** | `app/policies/webhook.py`, `app/services/webhook.py` | Enforces Standard Webhooks headers (`webhook-id`, `webhook-timestamp`, `webhook-signature`), `whsec_` base64 secret decoding, `±300s` replay window, raw-bytes HMAC-SHA256 verification before JSON parsing, and atomic `webhook_id` idempotency/conflict rejection. |
| **Offline Automated Verification Suite** | `tests/` | Unit and offline integration tests across 27 test files (`tests/test_*.py`), validating each policy/service boundary with mocked/fake external transports plus real local SQLite, Git, and subprocess `pytest` execution. |

## 3. Security & Known Limitations

- **Untrusted external data:** Briefs, `view()` snapshots, stakeholder replies, MCP tool descriptions, `deliver` payloads, and webhook bodies are all processed as `trusted: false` data.
- **RAM-only credentials:** Per-order `factory_token`, `app_token`, and `webhook_secret` are never written to SQLite; a worker restart invalidates in-flight queued orders (fail closed).
- **Known unimplemented submission components:** No automated GitHub issue creation under a harness identity exists; Relay `webhook_extractor`, Relay `probe_handler`, live HTTP webhook server startup in `main()`, and deferred-ticket post-webhook resumption are not wired yet.
