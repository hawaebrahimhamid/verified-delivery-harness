# Releases

## Release Gate & Publication Architecture

- **Verification & Deployment:** [`ReleaseManager.publish_release`](app/services/release_manager.py) gates publication on a passing `evaluate` ledger entry, runs `SubprocessTestRunner` (`pytest` inside the isolated product repository), calls [`LocalDeployer`](app/services/local_deployer.py) (which verifies the real Git `commit_sha` in `RepositoryManager`), persists `publication_pending`, calls `mark_build_complete` (or `report_change_live` for `kind == "change"`) via [`HaldenTrailClient`](app/services/halden_trail.py), and atomically promotes the live release in [`OrderStore`](app/order_store.py).
- **Schema Compliance:** [`app/policies/release.py`](app/policies/release.py) aligns outbound `mark_build_complete` payloads with the Week 2 Factory Contract (`version` required; `product_id`, `repo_url`, `commit_sha`, `image_digest`, `webhook_url`, `endpoints`, `notes` optional without fabricated metadata).

## Published Product Releases

- **Live releases persisted:** **`0`** (across `data/larkspur_run3_live.sqlite3` and all local SQLite databases).
- **Product repositories created:** **`0`** live Halden Trail or Larkspur Pantry product repositories have been completed (`product_repos = 0` across local databases).
- **Disclosed reason:** Larkspur Pantry Run 3 (`larkspur-order-1`) stopped during `Discovery` before reaching repository initialization, build, verification, or release publication (`state="failed"`, `stage="Discovery"`).
