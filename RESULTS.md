# Results

All figures below come directly from read-only inspection of local SQLite state and executed pytest runs. No metrics are estimated or extrapolated.

## 1. Live Sim Hours State (`data/larkspur_run3_live.sqlite3`)

- **Run / Order:** `order_id = larkspur-order-1`, `run_id = 01a2918b-eb46-74ca-ba87-fccd5f19e559`, `client_name = Larkspur Pantry`, `kind = new_product`, `virtual_now = 2026-03-08T18:00:00Z`
- **Terminal state:** `state = failed`, `stage = Discovery` (`note = "Discovery synthesis failed: Unknown or invalid persona_id 'roisin' in discovery plan."`)
- **Persisted row counts:**
  - `orders`: `1`
  - `discovered_role_tool_catalogs`: `2` (`factory`: `28` tools, `app`: `23` tools; exported without secrets to [`conversations/larkspur-order-1-discovery-tools.json`](conversations/larkspur-order-1-discovery-tools.json))
  - `discovered_tool_catalogs`: `1` (`app`: `23` tools)
  - `discovery_usage`: `0` stakeholder questions recorded
  - `product_molds`: `0`
  - `product_repos`: `0`
  - `build_ledger`: `0` (`0` tokens recorded, `$0.00` recorded stage cost, `0` commits)
  - `releases`: `0`
  - `deliveries`: `0`
  - `webhook_events`: `0`

## 2. Offline Verification Suite Results

Latest post-edit test run across the full harness test suite is recorded after completing documentation updates; prior focused verification results (all before documentation-only additions) passed cleanly:

| Scope | Outcome | Exit Code |
|---|---|---|
| Group 1: `tests/test_handlers.py`, `tests/test_order_orchestrator.py` | 38 passed (12.14s) | `0` |
| Group 2: `tests/test_relay.py` | 81 passed (5.03s) | `0` |
| Group 3: `tests/test_order_store.py` | 56 passed (14.03s) | `0` |
| Group 4: Discovery, Build, Release & Delivery (14 test modules) | 357 passed, 3 skipped* (74.43s) | `0` |

*\*All 3 skips occurred in `tests/test_repo_manager.py` because directory symlinks require elevated Windows privilege / Developer Mode (`[WinError 1314]`).*

- See final verification output reported in the submission summary for the post-documentation full suite count.
