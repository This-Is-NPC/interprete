---
use_cases:
  UC-ops-01: {dirty: false}
---

# Operations & Diagnostics Use Cases

## UC-ops-01 — Inspect Daemon Health, Capabilities, and Environment

- **Primary actor:** Operator / Consumer
- **Secondary actors:** None
- **Goal:** Verify daemon liveness, security posture, CPU features, loaded models, and supported formats.
- **Level:** User goal
- **Trigger:** Consumer calls `GET /health`, `GET /v1/capabilities`, or `GET /v1/models`, or Operator runs `interprete doctor`.
- **Preconditions:** For HTTP endpoints, daemon is running and caller supplies Bearer token if bound to a non-loopback address.
- **Main success scenario:**
  1. Driving Adapter validates optional Bearer token and routes request to `HealthService`.
  2. `HealthService` queries `ModelService` for installed/loaded model states and active session counters.
  3. `HealthService` reads process RSS and CPU SIMD capability flags.
  4. Driving Adapter returns JSON payload or formatted CLI diagnostics report.
- **Extensions:**
  - `1a.` Non-loopback bind started without `auth_token` -> Composition refuses startup with configuration error.
  - `1b.` Missing or invalid Bearer token on protected bind -> Driving Adapter returns `401 Unauthorized`.
- **Postconditions:** Caller receives accurate liveness, capability, and model status without altering state.
- **Requirements:** `FR-ops-01`, `FR-ops-02`, `NFR-05`, `NFR-07`

```mermaid
sequenceDiagram
  participant DA as Driving Adapter: http::system / cli
  participant APP as Application: HealthService
  participant DOM as Domain: model::Catalog
  participant DRV as Driven Adapter: FsModelCache
  participant CMP as Composition: config::validate_bind

  CMP->>DA: start_server(bind, auth_token)
  DA->>APP: get_health() / get_capabilities() / doctor()
  alt unauthorized on protected bind
    DA-->>DA: 401 UNAUTHORIZED
  else authorized
    APP->>DOM: supported_formats()
    APP->>DRV: list_installed_models()
    DRV-->>APP: installed_model_ids
    APP-->>DA: HealthReport / Capabilities
  end
```
