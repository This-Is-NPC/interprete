# Contributing

## Prerequisites

- `mise` (manages pinned Rust toolchain and tasks)
- System libraries: `libopus` (`pkg-config --libs opus`), `cmake`, C compiler
- Optional for live neural inference: `libonnxruntime.so` (configured via `ORT_DYLIB_PATH` or standard loader paths)

## Local Setup

```bash
mise install
mise run hooks:install
```

## Common Tasks

| Command | Purpose |
| --- | --- |
| `mise run format` | Format Rust code with `rustfmt` |
| `mise run lint` | Run `rustfmt --check`, `clippy -D warnings`, and `cargo-deny` |
| `mise run test` | Run unit and integration tests (`--locked`) |
| `mise run docs:check` | Verify relative Markdown links and heading anchors |
| `mise run usecases-check` | Validate UC frontmatter, `docs/gaps.md`, dirty flags, and Mermaid diagrams |
| `mise run check` | Run lint, tests, `docs:check`, and `usecases-check` |
| `mise run coverage` | Measure per-file test coverage via `cargo-llvm-cov` |
| `mise run clean` | Prune incremental and coverage caches to reclaim disk space (`--all` for full clean) |
| `mise run build` | Build the release binary |

## Documentation & Commit Rules

- Update `docs/internal/requirements.md`, `docs/internal/use-cases/*.md`, and `docs/gaps.md` in the same commit as code changes.
- Keep `docs/` strictly present-state; never add changelogs or migration history.
- Use Conventional Commits (`type(scope): subject`, imperative, lowercase, ≤50 chars).
- The `pre-push` hook runs `usecases-check --strict-clean` and `scripts/check`.
