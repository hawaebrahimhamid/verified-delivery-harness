# Discovery & Conversations Evidence

## Discovery Mechanism

- `WorldDiscoveryBridge` ([`app/services/world_discovery.py`](../app/services/world_discovery.py)) bridges async `WorldMcpClient` (`role="factory"` and optional `role="app"`) into synchronous `MoldSynthesizer` (`view()` and `ask_person()`).
- `app/services/discovery.py` and `app/order_store.py` enforce an atomic SQLite **60-question budget** per order (`MAX_QUESTIONS_PER_ORDER = 60`, `MAX_QUESTION_LENGTH = 500`).
- Discovered MCP tools are stored per order and per role (`factory` vs. `app`) via `OrderStore.save_discovered_tool_catalog` in `discovered_role_tool_catalogs` and `discovered_tool_catalogs`.

## Captured Live Discovery Artifact

From Larkspur Pantry Run 3 (`order_id`: `larkspur-order-1`, `run_id`: `01a2918b-eb46-74ca-ba87-fccd5f19e559`, `virtual_now`: `2026-03-08T18:00:00Z`), sanitized with all URLs/tokens stripped:

- [`larkspur-order-1-discovery-tools.json`](larkspur-order-1-discovery-tools.json)
  - **`factory` catalog:** 28 discovered tools (`view`, `ask_person`, `mark_build_complete`, `report_change_live`, `practice_reset`, plus all 23 domain tools).
  - **`app` catalog:** 23 discovered tools across `helpdesk_*`, `kitchen_*`, `orders_*`, `payments_*`, `policy_*`, `subscription_*`, and `teamchat_*`.

## Disclosed Gap

- **Stakeholder interview transcript (`ask_person` Q&A) and `ProductMold`: `0` completed.**
  During Run 3 synthesis (`stage="Discovery"`), the OpenRouter model (`openai/gpt-4o-mini`) proposed an unknown persona identifier (`"Discovery synthesis failed: Unknown or invalid persona_id 'roisin' in discovery plan."`), causing `OrderOrchestrator` to fail the order cleanly before any `ask_person` call was persisted (`discovery_usage: 0`, `product_molds: 0`).
- No fabricated or reconstructed stakeholder conversation is included.
