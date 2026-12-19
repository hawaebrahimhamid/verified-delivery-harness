# Verified Delivery Harness

A verification-gated software delivery harness for Sim Hours scenarios (`factory@1.0.0`). It accepts product orders over the Sim Hours MCP Relay (`describe`, `submit_order`, `order_status`, `deliver`), discovers world tools and client requirements over role-separated World MCP connections (`factory` vs. `app`), synthesizes an untrusted-data-framed `ProductMold`, generates and commits code inside an isolated Git product workspace, verifies builds with `pytest`, records releases via `mark_build_complete` / `report_change_live`, and serves live `deliver` traffic using `ModelDomainDeliveryHandler` and `DomainToolGateway`.

## Architecture Overview

- **Relay & Factory Interface:** [`app/relay.py`](app/relay.py), [`app/contract.py`](app/contract.py), [`app/handlers.py`](app/handlers.py), [`app/main.py`](app/main.py)
- **Persistence & Runtime State:** [`app/order_store.py`](app/order_store.py) (SQLite WAL with atomic claiming/idempotency), [`app/services/runtime_state.py`](app/services/runtime_state.py) (RAM-only tokens and process budget tracking), [`app/config.py`](app/config.py)
- **Autonomous Pipeline:** [`app/services/runtime_supervisor.py`](app/services/runtime_supervisor.py) -> [`app/services/order_orchestrator.py`](app/services/order_orchestrator.py)
  1. **Discovery & Synthesis:** [`app/services/world_mcp.py`](app/services/world_mcp.py), [`app/services/world_discovery.py`](app/services/world_discovery.py), [`app/services/discovery.py`](app/services/discovery.py), [`app/services/mold_synthesizer.py`](app/services/mold_synthesizer.py), [`app/policies/product_mold.py`](app/policies/product_mold.py)
  2. **Build & Git Isolation:** [`app/services/builder.py`](app/services/builder.py), [`app/services/stage_executor.py`](app/services/stage_executor.py), [`app/services/repo_manager.py`](app/services/repo_manager.py), [`app/policies/build_ledger.py`](app/policies/build_ledger.py), [`app/policies/model_router.py`](app/policies/model_router.py)
  3. **Verification & Release Gate:** [`app/services/test_runner.py`](app/services/test_runner.py), [`app/services/local_deployer.py`](app/services/local_deployer.py), [`app/services/release_manager.py`](app/services/release_manager.py), [`app/policies/release.py`](app/policies/release.py), [`app/services/halden_trail.py`](app/services/halden_trail.py)
  4. **Live Delivery & Webhooks:** [`app/services/domain_gateway.py`](app/services/domain_gateway.py), [`app/services/delivery_channel.py`](app/services/delivery_channel.py), [`app/services/model_delivery.py`](app/services/model_delivery.py), [`app/services/webhook.py`](app/services/webhook.py), [`app/policies/webhook.py`](app/policies/webhook.py)
- **Bootstrap:** [`app/services/runtime_bootstrap.py`](app/services/runtime_bootstrap.py)

## Setup & Running

1. Install Python dependencies (`.venv` uses Python 3.11) from [`requirements.txt`](requirements.txt).
2. Configure environment variables based on [`.env.example`](.env.example) (never commit `.env`):
   - `SIMHOURS_RELAY_URL`, `SIMHOURS_RELAY_KEY`
   - `SIMHOURS_MODEL_OPENAI_BASE_URL`, `SIMHOURS_MODEL_API_KEY`, `SIMHOURS_MODEL_ID`
   - `SIMHOURS_BUDGET_USD`, `SIMHOURS_MODEL_INPUT_USD_PER_1M`, `SIMHOURS_MODEL_OUTPUT_USD_PER_1M`, `SIMHOURS_MODEL_MAX_OUTPUT_TOKENS`
   - `DATABASE_PATH` (optional; defaults to `data/orders.sqlite3`)
3. Run the Relay worker:
   - Full autonomous worker: `python -m app.main`
   - Factory contract-check only (no orchestrator/LLM calls): `python -m app.main --relay-only`

## Tests

Run the offline verification suite:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

## Security & Secret Hygiene

[`.gitignore`](.gitignore) excludes `.env`, `.venv/`, `__pycache__/`, `*.py[cod]`, `.pytest_cache/`, `.coverage`, `htmlcov/`, `data/`, `*.sqlite3`, and `*.db`. Bearer tokens (`factory_token`, `app_token`) and `webhook_secret` are stripped before SQLite persistence in `app/handlers.py` and kept exclusively in RAM (`OrderRuntimeRegistry`).

## Current Submission Status & Gaps

See [`DESIGN.md`](DESIGN.md), [`CLAIMS.md`](CLAIMS.md), [`RESULTS.md`](RESULTS.md), [`RELEASES.md`](RELEASES.md), [`conversations/`](conversations/README.md), [`ledger/`](ledger/README.md), and [`deliveries/`](deliveries/README.md). Live Larkspur Pantry Run 3 (`larkspur-order-1`) discovered 28 `factory` tools and 23 `app` tools (`conversations/larkspur-order-1-discovery-tools.json`) before halting in `Discovery` due to an unknown `persona_id` (`'roisin'`); no completed product repository, build ledger rows, releases, or live deliveries exist yet.
