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
- **Trigger:** Operator runs `interprete models list|pull|remove`, Consumer or `GET /` web playground calls `POST /v1/models/{id}/pull`, or a request triggers lazy model load / idle eviction timer ticks.
- **Preconditions:** Writable `$DATA_DIR/models/` directory; network access for model pull.
- **Main success scenario:**
  1. Driving Adapter (`cli` or `http::system::pull_model`) invokes `ModelService::pull(model_id)` (or `list()` / `remove(model_id)`).
  2. `ModelService` looks up `ModelManifest` via `domain::model::find_manifest(model_id)`.
  3. `FsModelCache::pull` rejects placeholder checksums, streams each artifact to a temporary `.part` file, computes SHA-256, verifies against the pinned manifest digest, and atomically renames into `$DATA_DIR/models/<id>/`.
  4. On inference demand, `ModelService::resolve_stt` / `resolve_tts` / `resolve_vad` records last-used timestamp and driven engines lazily load their `ort` sessions.
  5. Periodic eviction task (`AppContainer::spawn_idle_eviction`) calls `ModelService::evict_idle()` to unload models idle longer than `idle_unload_secs`.
- **Extensions:**
  - `2a.` Unknown `model_id` -> returns `NOT_FOUND`.
  - `2b.` Manifest has no downloadable artifacts configured -> returns `VALIDATION_ERROR`.
  - `3a.` Placeholder or mismatched SHA-256 -> deletes temporary `.part` file and returns `INTEGRITY_ERROR`.
- **Postconditions:** Verified artifacts reside in `$DATA_DIR/models/<id>/`; idle RAM is reclaimed after timeout.
- **Requirements:** `FR-models-01`, `FR-models-02`, `NFR-04`, `NFR-06`

```mermaid
sequenceDiagram
  participant DA as Driving Adapter: cli / http::system
  participant APP as Application: ModelService
  participant DOM as Domain: model::find_manifest
  participant DRV as Driven Adapter: FsModelCache / OrtRuntime

  DA->>APP: pull(model_id) via CLI or POST /v1/models/{id}/pull
  APP->>DOM: find_manifest(model_id)
  alt unknown model_id
    DOM-->>APP: None (NOT_FOUND)
    APP-->>DA: 404 NOT_FOUND
  else manifest found
    APP->>DRV: FsModelCache::pull(manifest)
    alt placeholder or sha256 mismatch
      DRV-->>APP: Err(INTEGRITY_ERROR)
    else checksum valid
      DRV-->>APP: Ok(model_dir)
      APP-->>DA: PathBuf / 200 JSON { id, installed, path }
    end
  end
  loop every 30s idle check
    APP->>DRV: evict_idle() -> unload()
  end
```
