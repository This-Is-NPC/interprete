---
use_cases:
  UC-models-01: {dirty: true}
---

# Model Lifecycle Use Cases

## UC-models-01 — Manage, Download, Load, and Evict Models

- **Primary actor:** Operator / Consumer
- **Secondary actors:** Model Registry Host
- **Goal:** List catalog models, download artifacts with SHA-256 verification, remove models, lazily load sessions, and evict idle models.
- **Level:** User goal
- **Trigger:** Operator runs `interprete models list|pull|remove` or a request triggers lazy model load / idle eviction timer ticks.
- **Preconditions:** Writable `$DATA_DIR/models/` directory; network access for `models pull`.
- **Main success scenario:**
  1. Driving Adapter invokes `ModelService::pull(model_id)`.
  2. `ModelService` looks up `ModelManifest` in Domain catalog.
  3. `FsModelCache` streams each artifact to a temporary file, computes SHA-256, verifies against manifest digest, and atomically moves into `$DATA_DIR/models/<id>/`.
  4. On inference demand, `ModelService` lazily creates an `ort` session and tracks last-used timestamp.
  5. Periodic eviction task unloads models idle longer than `idle_unload_secs`.
- **Extensions:**
  - `2a.` Unknown `model_id` -> returns `NOT_FOUND`.
  - `3a.` SHA-256 mismatch -> deletes temporary file and returns `INTEGRITY_ERROR`.
- **Postconditions:** Verified artifacts reside in `$DATA_DIR/models/<id>/`; idle RAM is reclaimed after timeout.
- **Requirements:** `FR-models-01`, `FR-models-02`, `NFR-04`, `NFR-06`

```mermaid
sequenceDiagram
  participant DA as Driving Adapter: cli / http::system
  participant APP as Application: ModelService
  participant DOM as Domain: model::Catalog
  participant DRV as Driven Adapter: FsModelCache / OrtRuntime

  DA->>APP: pull_model(model_id)
  APP->>DOM: find_manifest(model_id)
  alt unknown model_id
    DOM-->>APP: Err(NOT_FOUND)
  else manifest found
    APP->>DRV: download_and_verify(manifest)
    alt sha256 mismatch
      DRV-->>APP: Err(INTEGRITY_ERROR)
    else checksum valid
      DRV-->>APP: Ok(model_dir)
      APP-->>DA: InstalledModel
    end
  end
  loop every idle_check_interval
    APP->>DRV: evict_idle_sessions(idle_unload_secs)
  end
```
