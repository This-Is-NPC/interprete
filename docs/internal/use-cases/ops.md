---
use_cases:
  UC-ops-01: {dirty: false}
---

# Operations & Diagnostics Use Cases

## UC-ops-01 — Inspect Daemon Health, Capabilities, and Environment

- **Primary actor:** Operator / Consumer
- **Secondary actors:** None
- **Goal:** Verify daemon liveness, security posture, CPU features, ONNX Runtime availability, loaded models, and supported formats, and serve the simplified offline web playground (`GET /`).
- **Level:** User goal
- **Trigger:** Consumer opens `GET /` or calls `GET /health`, `GET /v1/capabilities`, or `GET /v1/models`, or Operator runs `interprete doctor`.
- **Preconditions:** For HTTP endpoints, daemon is running and caller supplies Bearer token if bound to a non-loopback address.
- **Main success scenario:**
  1. Driving Adapter validates optional Bearer token and loopback Host/Origin guards (`auth::security_middleware`) and routes request to `HealthService`.
  2. `HealthService` queries `ModelService` for installed/loaded model states and active session counters.
  3. `HealthService` reads process RSS, CPU SIMD capability flags, and ONNX Runtime shared library availability (`doctor`).
  4. Driving Adapter returns JSON payload or formatted CLI diagnostics report.
- **Extensions:**
  - `1a.` Non-loopback bind started without `auth_token` -> Composition (`AppConfig::resolve_and_validate_bind`) refuses startup with `UNAUTHORIZED`.
  - `1b.` Missing or invalid Bearer token on protected bind -> Driving Adapter returns `401 Unauthorized`.
- **Postconditions:** Caller receives accurate liveness, capability, and model status without altering state.
- **Requirements:** `FR-ops-01`, `FR-ops-02`, `NFR-05`, `NFR-07`

```mermaid
sequenceDiagram
  participant DA as Driving Adapter: http::system / http::playground / cli
  participant APP as Application: HealthService / ModelService
  participant DOM as Domain: model::builtin_catalog
  participant DRV as Driven Adapter: FsModelCache
  participant CMP as Composition: AppConfig::resolve_and_validate_bind

  CMP->>DA: serve_unix / serve_tcp(bind, auth_token)
  DA->>APP: health() / capabilities() / models() / doctor()
  alt unauthorized on protected bind
    DA-->>DA: 401 UNAUTHORIZED
  else authorized
    APP->>DOM: builtin_catalog()
    APP->>DRV: is_installed(manifest)
    DRV-->>APP: installed flags
    APP-->>DA: HealthReport / CapabilitiesReport / DoctorReport
  end
```
