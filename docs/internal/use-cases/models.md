---
use_cases:
  UC-models-01: {dirty: false}
---

# Model Lifecycle Use Cases

## UC-models-01 — Manage, Download, Load, and Evict Models

- **Primary actor:** Operator / Consumer
- **Secondary actors:** Model Registry Host
- **Goal:** List catalog models, download artifacts with per-model serialization and SHA-256 verification, remove unused models, lazily load sessions under `EngineLease` guards, and evict idle models.
- **Level:** User goal
- **Trigger:** Operator runs `interprete models list|pull|remove`, Consumer or `GET /` web playground calls `POST /v1/models/{id}/pull`, daemon runs startup preload validation (`runtime.preload`), an inference request resolves an engine, or the `30 s` idle eviction timer ticks.
- **Preconditions:** Writable `$DATA_DIR/models/` directory; HTTPS network access for model pull.
- **Main success scenario:**
  1. Driving Adapter (`cli` or `http::system::pull_model`) invokes `ModelService::pull(model_id)` (or `list()` / `remove(model_id)`).
  2. `ModelService` looks up `ModelManifest` via `domain::model::find_manifest(model_id)` and acquires the per-model async mutex (`lock_for(model_id)`).
  3. `FsModelCache::pull` validates `model_id`, relative artifact paths, and non-placeholder 64-char hex SHA-256 digests; streams each artifact over HTTPS within bounded size limits into a unique temporary `.part` file guarded by `TempFileGuard`, verifies SHA-256, syncs to disk, and atomically renames into `$DATA_DIR/models/<id>/`.
  4. On inference demand, `ModelService::resolve_stt` / `resolve_tts` / `resolve_vad` acquires the per-model async mutex and issues an `EngineLease<T>` incrementing the active-use counter and updating `last_used`; driven engines lazily load their ONNX sessions and publish loaded state via lock-free `AtomicBool`. Dropping the lease decrements `active` and refreshes `last_used`.
  5. Periodic eviction task (`AppContainer::spawn_idle_eviction`, stopped via `CancellationToken`) calls `ModelService::evict_idle()` every `30 s`, acquiring each candidate's per-model lock, confirming `active == 0` and idle duration `>= idle_unload_secs`, and invoking `unload()` on a blocking thread.
- **Extensions:**
  - `2a.` Unknown `model_id` -> returns `404 NOT_FOUND`.
  - `2b.` Manifest has no downloadable artifacts configured -> returns `400 VALIDATION_ERROR`.
  - `2c.` `ModelService::remove(model_id)` called while `active > 0` leases exist -> returns `429 CAPACITY_EXHAUSTED`.
  - `3a.` Placeholder SHA-256, oversized artifact, download failure, or checksum mismatch -> `TempFileGuard` unlinks the unique `.part` file and returns `INTEGRITY_ERROR` / `INTERNAL_ERROR`.
- **Postconditions:** Verified artifacts reside in `$DATA_DIR/models/<id>/`; active engines remain pinned by `EngineLease` while idle RAM is reclaimed after `idle_unload_secs`.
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
    critical acquire per-model async mutex
      APP->>APP: lock_for(model_id).lock()
      APP->>DRV: FsModelCache::pull(manifest) [HTTPS + unique .part + atomic rename]
    end
    alt placeholder, size cap, or sha256 mismatch
      DRV-->>APP: Err(INTEGRITY_ERROR) [TempFileGuard unlinks .part]
    else checksum valid
      DRV-->>APP: Ok(model_dir)
      APP-->>DA: PathBuf / 200 JSON { id, installed }
    end
  end
  opt inference request resolves engine
    APP->>APP: resolve_*() -> EngineLease (active += 1)
    APP->>DRV: lazy session load (AtomicBool loaded = true)
    APP->>APP: drop(EngineLease) (active -= 1, refresh last_used)
  end
  loop every 30s until shutdown CancellationToken
    APP->>APP: evict_idle() [skip active > 0, lock per model]
    APP->>DRV: unload() (AtomicBool loaded = false)
  end
```
