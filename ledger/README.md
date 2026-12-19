# Build Ledger & Traceability Evidence

## Ledger & Routing Architecture

- **Schema & Policy Validation:** [`app/policies/build_ledger.py`](../app/policies/build_ledger.py) validates immutable build records across the four stages (`analyse`, `plan`, `implement`, `evaluate`) requiring `product`, `order_id`, `stage`, `harness`, `model`, integer `tokens`, finite non-negative `cost`, `time`, `outcome`, and `commit` (7–40 hex SHA or `None`).
- **Stage Routing:** [`app/policies/model_router.py`](../app/policies/model_router.py) routes each stage strictly through `ModelRouter.route_stage(...)` using configured `harnesses`, `models`, and `stage_routes`.
- **Execution & Telemetry:** [`app/services/builder.py`](../app/services/builder.py) and [`app/services/stage_executor.py`](../app/services/stage_executor.py) require actual provider token/cost telemetry (`require_actual_cost=True`) backed by [`app/services/runtime_state.py`](../app/services/runtime_state.py) (`BudgetTracker`) and [`app/services/model_providers.py`](../app/services/model_providers.py) (`openai/gpt-4o-mini` pinned at `$0.15` / `$0.60` per 1M tokens under `$2.50` ceiling).

## Recorded Live Ledger Evidence

- **Persisted `build_ledger` records across local runtime databases:** **`0`**
  - `data/larkspur_run3_live.sqlite3`: `build_ledger = 0` (Run 3 stopped at `stage="Discovery"` before entering `Builder`).
  - `data/larkspur_contract_check.sqlite3`, `data/larkspur_run.sqlite3`, `data/larkspur_run3.sqlite3`, `data/orders.sqlite3`: `build_ledger = 0`.
- **Offline verification:** Traceability, budget enforcement, stage sequencing, and real local Git commit capture are verified offline in `tests/test_build_ledger.py`, `tests/test_builder.py`, `tests/test_stage_executor.py`, and `tests/test_runtime_bootstrap.py`.
