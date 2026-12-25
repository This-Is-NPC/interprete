# Contributing

## Prerequisites

- `mise` (manages pinned Rust toolchain `1.100.1` with `rustfmt`, `clippy`, `llvm-tools`, plus `cargo-deny` and `cargo-llvm-cov`)
- System libraries: `libopus` (`pkg-config --libs opus`), `cmake`, C compiler
- Optional for live neural inference: `libonnxruntime.so` (configured via `ORT_DYLIB_PATH` or auto-discovered from standard/multiarch paths and `~/.cache/uv`)

## Local Setup

```bash
mise install
mise run hooks:install
```

## Common Tasks

| Command | Script | Purpose |
| --- | --- | --- |
| `mise run format` | `scripts/format` | Format Rust code with `rustfmt` |
| `mise run lint` | `scripts/lint` | Run `cargo fmt --all -- --check`, `cargo clippy --all-targets --locked -- -D warnings`, and `cargo-deny --offline check licenses bans sources` |
| `mise run test` | `scripts/test` | Run unit and integration tests (`cargo test --all-targets --locked`) |
| `mise run docs:check` | `scripts/docs-check` | Verify relative Markdown links and heading anchors across `README.md` and `docs/**/*.md` |
| `mise run usecases-check` | `scripts/usecases-check` | Validate UC frontmatter, `docs/gaps.md`, dirty flags, and Mermaid diagrams |
| `mise run check` | `scripts/check` | Run `lint`, `test`, `docs-check`, and `usecases-check` (honors `USECASES_STRICT_CLEAN=1`) |
| `mise run coverage` | `scripts/coverage` | Measure per-file test coverage via `cargo llvm-cov --locked --summary-only` |
| `mise run clean` | `scripts/clean` | Prune incremental, doc, and coverage caches to reclaim disk space (`--all` for full `cargo clean`) |
| `mise run build` | `scripts/build` | Build the release binary (`cargo build --release --locked`) |
| `mise run bench` | `scripts/bench` | Run live CPU latency and RTF benchmarks across installed ONNX engines (`interprete bench`) |
| `mise run hooks:install` | `scripts/install-hooks` | Point git hooks to `.githooks` |

## Documentation & Commit Rules

- Update `docs/internal/requirements.md`, `docs/internal/use-cases/*.md`, and `docs/gaps.md` in the same commit as code changes.
- Keep `docs/` strictly present-state; never add changelogs or migration history.
- Use Conventional Commits (`type(scope): subject`, imperative, lowercase, ≤50 chars).
- The `.githooks/pre-push` hook runs `USECASES_STRICT_CLEAN=1 ./scripts/check` (enforcing `usecases-check --strict-clean` alongside lint, tests, and docs checks).
