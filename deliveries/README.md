# Deliveries & Traffic Evidence

## Delivery & Webhook Architecture

- **Factory `deliver` handler:** [`app/handlers.py`](../app/handlers.py) (`deliver()`) enforces atomic `request_id` idempotency (`OrderStore.claim_delivery` / `finalize_delivery`), requires an active `live_release`, attaches `served_by_version`, caps summaries at 2,000 characters, and scrubs runtime secrets on transport failure.
- **Channel & Domain Execution:** [`app/services/delivery_channel.py`](../app/services/delivery_channel.py) (`DomainToolGatewayDeliveryDispatcher`) and [`app/services/model_delivery.py`](../app/services/model_delivery.py) (`ModelDomainDeliveryHandler`) execute `deliver` requests grounded in the live `ProductMold`, persisted `role="app"` tool catalog, and retained RAM `app_token` via [`app/services/domain_gateway.py`](../app/services/domain_gateway.py).
- **Webhook Verification:** [`app/policies/webhook.py`](../app/policies/webhook.py) and [`app/services/webhook.py`](../app/services/webhook.py) implement Standard Webhooks (`whsec_`, ±300s timestamp window, raw-bytes HMAC-SHA256) and SQLite `webhook_events` deduplication; [`app/main.py`](../app/main.py) defines HTTP `POST /webhooks/{order_id}`.

## Live Traffic Evidence & Disclosed Gaps

- **Live Larkspur deliveries (`data/larkspur_run3_live.sqlite3`):** **`0` rows** (`deliveries = 0`, `webhook_events = 0`, `releases = 0`), because Run 3 halted in `Discovery`.
- **Synthetic contract-check deliveries:** Local contract-check DBs (`data/larkspur_contract_check.sqlite3`, `data/larkspur_run.sqlite3`, `data/larkspur_run3.sqlite3`, `data/orders.sqlite3`) contain `1` finalized synthetic contract-check rejection (`Product has no live release`) from Relay Contract Check runs.
- **Known runtime gaps:** `webhook_extractor` and `probe_handler` remain unconfigured (`None`) in `app/main.py`; `main()` does not launch an ASGI HTTP server for `create_app()`; and automatic deferred-ticket resumption after `approval.decided` / `refund.settled` webhooks is not yet implemented.
