---
name: commit
description: Commits changes with a concise conventional commit message prefix (feat, fix, refactor, test, docs, style, perf, chore). Use this skill whenever the user asks to commit, run /commit, or save changes to git (commit only, no git push).
---

# Commit Skill

Automated runbook to safely verify, stage, and commit changes with a standard conventional commit prefix to the local git repository (**commit only, no push**).

---

## Mandatory Pre-Commit Requirements

Before committing, **ALWAYS** perform the following checks in order:

1. **Ensure all tests, checks, and release build pass (when code exists)**:
   - If `Cargo.toml` is present, run the workspace test suite, target check, and release build:
     ```powershell
     cargo test --workspace
     cargo check --workspace --all-targets
     cargo build --release --workspace
     ```
   - If any test, check, or release build fails, do **not** proceed with commit until resolved.
   - For documentation-only changes (skipping the release build when no Rust/shader/asset code changed), verify markdown structure, relative links, and alignment with project decisions.

2. **Update Existing Documentation if Applicable**:
   - Review the diff to identify any changed subsystems, pipeline stages, color/sidecar schemas, crate boundaries, UI flows, or configuration.
   - Update `docs/design.md`, any additional guides in `docs/`, and `README.md` as applicable so documentation stays accurate and aligned with the repository.

3. **Verify Staging Hygiene**:
   - Confirm no build outputs (`target/`), large sample RAW files, local caches, temporary scratch files, logs, or secrets are staged unintentionally.

---

## Commit Message Prefix Standards

Every commit message **MUST** be a small, concise, one-liner using the appropriate prefix:

| Prefix | Description | Example |
| :--- | :--- | :--- |
| `feat:` | New feature, tool module, or functional capability | `feat: add agx tone mapper wgsl compute pass` |
| `fix:` | Bug fix or regression patch | `fix: clamp tile apron bounds on crop edge` |
| `refactor:` | Code restructuring without behavior changes | `refactor: extract color matrix interpolation helper` |
| `style:` | UI layout, theme, formatting, or visual adjustments | `style: align develop inspector slider spacing` |
| `test:` | Adding, updating, or fixing unit/integration tests | `test: add golden pixel tests for linear wb` |
| `docs:` | Documentation, design doc, or guide updates | `docs: add initial design doc for raw editor` |
| `perf:` | Performance improvements or memory/GPU optimizations | `perf: reuse rgba16f ping-pong textures across drags` |
| `chore:` | Dependency bumps, build scripts, gitignore, or maintenance | `chore: initialize rawsuite-develop cargo workspace` |

> [!IMPORTANT]
> - Always keep the commit message concise, one-liner, and under 72 characters.
> - Use imperative mood (e.g., `feat: add ...`, not `feat: added ...`).
> - Do not add a trailing period.
> - **COMMIT ONLY**: Do **NOT** push to remote. Never run `git push` unless the user explicitly asks to push in a separate prompt.

---

## Execution Runbook

### Step 1: Verify Tests, Checks & Release Build Pass
If `Cargo.toml` exists and code/assets changed, run tests, check all targets, and build release binaries with zero failures:
```powershell
cargo test --workspace
cargo check --workspace --all-targets
cargo build --release --workspace
```

### Step 2: Ensure Documentation & Hygiene Are Updated
Confirm that relevant design/architecture docs in `docs/` and `README.md` reflect the changes being committed.

### Step 3: Inspect Status & Stage Changes
Review all modifications:
```powershell
git status -s
git diff
```
Stage all intended changes (including documentation, code, and assets):
```powershell
git add -A
```
Verify staged files with `git status -s`. Ensure no unintended files (`target/`, large untracked RAW images, scratch files, secrets, local logs) are staged.

### Step 4: Formulate Commit Message
1. Identify the primary category of changes (`feat`, `fix`, `refactor`, `style`, `test`, `docs`, `perf`, `chore`).
2. Draft a clear, concise one-liner with the corresponding prefix (e.g. `docs: add initial design doc for raw editor`).

### Step 5: Commit Changes (Local Only)
Execute the commit:
```powershell
git commit -m "<type>: <concise description>"
```

### Step 6: Confirm & Report
Verify that the commit was created and report the commit hash and one-liner message to the user:
```powershell
git log -1 --oneline
```
> [!WARNING]
> Stop here! Do **NOT** execute `git push`.
