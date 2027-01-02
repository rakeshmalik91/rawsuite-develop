# RawSuite Base Repository Migration Plan

## Status and objective

This document defines a staged plan for creating a `rawsuite-base` repository
and moving genuinely shared RawSuite modules, icon assets, and test data into
it. It is a migration plan, not authorization to move every similarly named
file. Each candidate must be checked for semantic parity, ownership, licensing,
and release impact before extraction.

The primary target consumers are:

- `rawsuite-develop`
- `rawsuite-pick`

`rawsuite-starstacker` is a small, optional consumer. Consider it only for a
small, directly useful shared asset or utility; adopting the base repository
must not require a broad StarStacker refactor, dependency expansion, or
reorganization. StarStacker participation is neither a migration goal nor a
blocker.

The objective is to establish one maintained source for code and assets that
are genuinely shared by Develop and Pick, reduce drift between those consumers,
and keep each product's domain behavior and release process independently
testable.

## Current-state inventory

The following is an initial inventory from the three local repositories. Treat
it as a baseline for discovery, not as a final classification of every file.
Detailed migration discovery is for Develop and Pick; StarStacker receives
only a lightweight screen for an obvious, low-cost reuse candidate.

### Repository and crate boundaries

- Develop is a Cargo workspace with separate core, IO, GPU, AI, CLI, and app
  packages.
- Pick is a Cargo workspace with separate core, IO, GPU, and app packages.
- StarStacker is a small tool with a single root Cargo package and GUI/CLI
  binaries. Its `star_trail_core` directory is not currently a Cargo workspace
  member. Do not restructure it merely to match the photo apps' workspaces.
- The three products have separate domain models and image-processing
  pipelines. Shared crates must not depend on product crates or become a
  backdoor for coupling the applications together.

### Code candidates

- The Develop and Pick app icon registries and SVG texture loaders have the
  same overall design, with small differences such as logging and each
  product's icon list.
- Their generic `resources/icons` sets currently contain 53 SVGs with the
  same names and identical contents, plus six additional generic UI SVGs used
  by Develop. Pick's `rawsuite-pick.svg` and Develop's
  `rawsuite-develop-app/resources/icons/rawsuite-develop.svg` are app branding,
  not generic UI icons. Pick's `resources/test-images/vector.svg` is a test
  fixture, not an interface icon.
- An initial same-name source comparison found `tray.rs` byte-identical under
  the two photo apps' `src/app` directories. Other same-named app modules
  differ; similar names alone are not evidence that they should move.
- Similarly named IO modules such as `export.rs`, `extended_formats.rs`,
  `focus_point.rs`, and `raw_preview.rs` differ between Develop and Pick. Their
  common concepts should be reviewed separately; do not move these files
  wholesale without a behavior/API comparison.
- Logging, single-instance handling, updater, Windows shell, and widget code
  are additional candidates for a deeper side-by-side audit. Their platform
  and UX differences must be preserved.
- The three repos have similarly named root `build-all.bat`, `run-tests.bat`,
  `package-release.bat`, and `zip-source.bat` scripts. Their behavior already
  differs (for example, test flags/checks and release build/package details),
  so centralization needs explicit per-product configuration and adapters.
- Each repo also has its own GitHub Actions CI and release workflows. CI
  overlaps in Rust setup, lint/test, and platform setup; release workflows
  share a high-level resolve/verify/build/publish shape but differ in matrices,
  binary sets, AI/runtime assets, installers, and package formats.

### Asset and fixture candidates

- Develop and Pick each have more than one hundred tracked files under
  `resources`; the directories contain product resources as well as test
  inputs, expected outputs, and sidecars.
- Some photo fixtures are very large camera RAW files. Pick also has a broad
  format-coverage set, while Develop has denoise, sharpen, and edit reference
  inputs/outputs. Moving all of these into every consumer would increase
  checkout, clone, and CI costs.
- Develop has ignored local test images. Ignored or local-only data is not
  automatically part of the migration.
- StarStacker's `assets/test-output` contains rendered image/video outputs.
  These should not be classified as reusable test fixtures until their
  generation, purpose, and expected-result role are confirmed.
- Product logos, screenshots, example projects, model outputs, and
  application-specific fixtures remain product-owned unless a concrete
  cross-product test needs them.

### Proposed common-place whitelist

This is the explicit first-pass list of what belongs in `rawsuite-base`.
Anything not listed here stays in its product repository unless the inventory
phase approves it through the same gate. "Keep common" means one canonical
source in the base repository, not that every consumer must use every item.

| Common module/feature | Canonical location in `rawsuite-base` | Status and scope |
| --- | --- | --- |
| All 59 generic UI SVGs from the Develop and Pick icon sets: 53 identical in both, plus six currently used only by Develop | `crates/rawsuite-base-assets/assets/icons/` | First-wave shared assets, whether currently used by one or both apps. Keep Develop/Pick/StarStacker app icons and branding local; keep SVG test fixtures with their tests. |
| Shared icon names/catalog and asset validation for all 59 generic UI icons | `rawsuite-base-assets` static catalog and crate tests | First-wave shared metadata and validation. Keep `egui`/`resvg` texture loading in each app initially; share the renderer only if that later meets both apps' dependency and behavior requirements. |
| Tray support from Develop/Pick `src/app/tray.rs` | Candidate: `crates/rawsuite-base-app-support/src/tray.rs` | First shared-code candidate: current files are byte-identical. Move only after confirming lifecycle, platform cfg, and app integration behavior; otherwise keep both local. |
| Small synthetic fixtures used by both photo apps for the same common contract | `test-data/common/` with a checksummed manifest | Conditional future shared test data. No specific fixture is approved yet; first prove that both products need the same fixture and that it is small, redistributable, and non-sensitive. |
| Common local build, test, packaging, and source-archive orchestration | `scripts/` with product profiles/config under `products/` | Centralize shared mechanics and keep thin product-repo entry points that call the pinned common scripts with a product profile. Preserve intentional differences such as Develop AI features, Pick test corpus requirements, and StarStacker optionality. |
| CI and GitHub release workflow orchestration | `.github/workflows/reusable-ci.yml`, `.github/workflows/reusable-release.yml`, plus shared actions/scripts as needed | Make reusable workflows the canonical implementation; product repos retain thin trigger/permission wrappers and product release manifests/hooks for their matrices, binaries, assets, signing, installer, and format differences. Pin reusable workflow/action references immutably. |

Do not treat the `tray.rs` row or the conditional fixture row as completed
migrations. The first implementation milestone is the shared icon catalog;
the first code milestone is gated on the tray audit. The build/test/release
automation rows are approved as migration goals, with per-product adapters
retained for meaningful differences. No other code module is currently
approved for the common whitelist.

### Initial path-level migration matrix

| Candidate paths | Initial disposition | Required action |
| --- | --- | --- |
| Generic UI SVGs in `rawsuite-develop/resources/icons/` and `rawsuite-pick/resources/icons/` | Move the full 59-icon union to the base asset catalog: 53 matching icons plus six Develop-only generic UI icons. Exclude `rawsuite-pick.svg`, the Develop app icon, StarStacker's app icon, and `resources/test-images/vector.svg`. | Inventory by role, verify names/hashes and SVG parsing, then update both registries to consume the base catalog. Do not treat "used by only one app" as a reason to keep a generic UI icon duplicated. |
| `rawsuite-develop-app/src/app/icons.rs` and `rawsuite-pick-app/src/app/icons.rs` | Shared-design candidate, not an automatic move. The loaders are parallel but use different logging facades and icon use. | First redirect the complete generic SVG catalog to base assets. Consider a renderer crate later if both products can use one API without forcing unwanted GUI dependencies. |
| Develop and Pick `src/app/tray.rs` | Exact-source candidate: same-named files were byte-identical in the initial comparison. | Check platform behavior, call sites, and app shutdown/lifecycle assumptions; then extract as a small app-support slice if both consumers still use it. |
| Root `build-all.bat`, `run-tests.bat`, `package-release.bat`, `zip-source.bat` in Develop, Pick, and optionally StarStacker | Centralize shared command orchestration in versioned `rawsuite-base/scripts/`; retain tiny repo-local wrappers and product profiles. | Diff existing script behavior and define product profiles/options before moving. Keep product-only build features, corpus setup, packaging layouts, and StarStacker integration opt-in. Choose a pinned, reproducible way for local wrappers to invoke the shared scripts; do not download from a floating branch. |
| `.github/workflows/ci.yml` and `.github/workflows/release.yml` in Develop and Pick; StarStacker optional | Unify common orchestration in reusable workflows in `rawsuite-base`; repo-local workflows call those workflows with product config. | Keep permissions, triggers, secrets, and repository-specific release ownership in callers. Preserve per-product target matrices and packaging steps through declarative profiles or narrow hooks; do not force identical artifacts. Pin cross-repository workflow references to immutable commit SHAs and test workflow access/checkout behavior. |
| Develop and Pick app `logging.rs`, `single_instance.rs`, `updater.rs`, `win_shell.rs`, `widgets.rs` | Audit candidates; not yet approved for extraction. | Compare implementations, OS cfgs, logging types, user-visible behavior, and error handling. Keep any platform/product adapters local. |
| Develop and Pick app `filmstrip.rs`, `folder_tree.rs`, `fullscreen.rs`, `inspector.rs`, `shortcuts*.rs`, `viewport.rs`, `file_ops.rs`, and `video.rs` (Pick only) | Product behavior; do not move wholesale. | Extract a narrow primitive only if it has stable semantics and multiple real callers. Preserve each app's editing, selection, comparison, and video UX. |
| `rawsuite-develop-io/src/{export,extended_formats,focus_point,raw_preview}.rs` and `rawsuite-pick-io/src/{export,extended_formats,focus_point,raw_preview}.rs` | Same concepts, different source and current APIs. | Add parity tests/use cases and map format/error/metadata behavior first. Share a small type or helper only if the behavior is truly common; retain separate orchestration. |
| Develop core (`document`, `history`, `mask`, `params`, `color`, `tile`) and Pick core (`model`, `grouping`) | Separate domain models. | Keep in product repos. Do not introduce a base crate dependency between either product core and the other product. |
| Develop/Pick GPU crates, Develop AI crate, and StarStacker's image/stacking pipeline | Product-specific implementations and performance constraints. | No initial migration. Reconsider an individual pure algorithm only with benchmark evidence, tests, and at least two concrete consumers. |
| Develop `resources/denoise-test`, `sharpen-test`, `edit-test`, and ignored `test-images-gitignored` | Product-owned reference corpus or local-only inputs. | Keep local unless a specific cross-product test is identified; review rights, metadata, sidecars, and data sensitivity. Never move ignored files by default. |
| Pick `resources/test-images` | Format and feature-coverage corpus, much of it binary and some files very large. | Identify the smallest shared parser fixtures; keep Pick-only format/video/Procreate cases local. Put approved large fixtures behind explicit LFS/artifact handling. |
| StarStacker `assets/test-output`, screenshots, and `assets/icons/rawsuite-starstacker.svg` | Product outputs, documentation images, and brand assets. | Keep local. Promote a generated output only if it is a deterministic golden test with a documented producer, expected checksum/tolerance, and redistribution rights. |

## Target architecture

Create a standalone `rawsuite-base` Git repository with a small Cargo workspace
and non-code asset/test-data areas. Keep package boundaries based on
independently reusable APIs rather than creating one broad "common" crate.

Suggested initial layout:

```text
rawsuite-base/
  Cargo.toml
  crates/
    rawsuite-base-assets/
      Cargo.toml
      src/
      assets/icons/
    # Add further crates only after a candidate passes the extraction gate.
  test-data/
    manifest.toml
    small/
    large/                 # optional/LFS or externally fetched data
  docs/
    contributing.md
    test-data.md
  scripts/
    build/
    test/
    package/
    source-archive/
  products/
    develop.toml
    pick.toml
  .github/workflows/
    reusable-ci.yml
    reusable-release.yml
```

### Crate responsibilities

1. **`rawsuite-base-assets` (first package):**
   - Own the canonical reusable SVG icon set and its stable names.
   - Expose embedded SVG strings or a typed, static icon catalog; do not
     require callers to copy files out of the dependency at runtime.
   - Keep `egui`, `eframe`, and `resvg` out of this package if it only provides
     static asset data. Each consumer can initially retain its existing
     renderer.
   - Add an API or test that makes missing/duplicate icon names visible.

2. **Shared app/UI crate (optional later):**
   - Consider a `rawsuite-base-egui` crate only after proving at least two
     consumers need the same widget or SVG rendering behavior.
   - Keep GUI dependencies and feature choices explicit; avoid forcing
     StarStacker or CLI-only consumers to inherit unused desktop dependencies.
   - Keep product-specific labels, layout, and interactions in the products.

3. **Shared platform/app-support crate(s) (optional later):**
   - Extract narrowly scoped utilities only after auditing Windows, macOS, and
     Linux behavior and the callers' lifecycle assumptions.
   - Do not mix logging, updater, tray, window integration, and unrelated
     helpers into an unbounded catch-all package.

4. **Test data:**
   - Keep test data outside normal runtime crates and release packages.
   - Use a manifest with stable fixture IDs, purpose, source/rights, size,
     checksum, and whether the fixture is required or optional.
   - Prefer small synthetic fixtures for ordinary CI. Store large RAW/video
     inputs in Git LFS or a versioned external artifact store only after
     verifying access, licensing, privacy, and reproducibility.
   - Tests must fail with a clear setup error when a required fixture is
     unavailable; do not silently skip a required regression test.

5. **Build/release automation:**
   - Store common local build, test, package, and source-archive mechanics in
     versioned scripts in `rawsuite-base`. Expose stable options and product
     profiles instead of maintaining copied full scripts in each consumer.
   - Keep small root-level wrappers in each product repository so existing
     developer commands continue to work. Wrappers must call a pinned
     checkout/submodule or another reviewed immutable distribution of the
     common scripts; no machine-specific absolute paths or floating-branch
     downloads.
   - Put common CI and release orchestration in reusable GitHub workflows
     called by thin product-repo workflows. Keep caller-owned triggers,
     permissions, secrets, and release identity local; pass explicit product
     config for build targets, features, artifacts, installers, signing, and
     release notes.
   - Pin reusable workflow/action references to immutable commit SHAs. Ensure
     workflow permissions are least-privilege and secrets are passed
     deliberately; test cross-repository access, checkout of the caller repo,
     and artifact handoff before deleting old workflows.
   - Unify the lifecycle and policy where possible, not the output artifact
     list: Develop's AI/runtime payloads, Pick's product package, and optional
     StarStacker targets remain product-specific configuration/hooks.

## Migration principles and exclusions

- Establish a single source of truth only for files with verified shared
  behavior or identical asset content.
- Preserve product-specific public APIs through thin adapters where necessary;
  avoid broad simultaneous refactors of the consumers.
- Keep shared code independent of Develop, Pick, and StarStacker crates.
- Do not centralize dependency versions merely because several manifests
  currently use the same version. Upgrade policy remains a separate decision.
- Do not move user photos, local caches, ignored test data, generated output,
  model weights, or proprietary reference images without explicit ownership
  and licensing review.
- Do not put enormous binary fixtures in normal Rust crate packages or embed
  test data in shipped application binaries.
- Keep product logos and branding separate from generic interface icons.
- Preserve each product's existing offline build/test path unless a test is
  explicitly classified as requiring an optional fixture download.

### Product capability and optimization boundaries: Pick vs Develop

Pick is a viewing, culling, and selection product; Develop is an editor that
changes image state and manages editing-specific parameters, masks, and
sidecars. That capability difference is only one part of the boundary. Pick
may prioritize interaction latency and throughput, while Develop may place
more weight on output fidelity, editing precision, or predictable
non-destructive state. These are hypotheses to validate per workflow, not
assumptions to impose on every subsystem. Shared filenames or similar UI
concepts do not make implementations or optimization goals interchangeable.

For every same-named or conceptually related Pick/Develop module:

1. Write down what each product promises to the user and which state it owns.
   In particular, distinguish read/display/selection behavior from
   edit/transform/persist behavior.
2. Record workload and success criteria for each consumer: representative
   input sizes/formats, latency and throughput expectations, memory limits,
   output-quality or precision requirements, and correctness/error behavior.
   Use measurements and product requirements; do not infer priorities from a
   code diff.
3. Compare caller flows, data models, side effects, supported formats, error
   handling, and tests. Classify each difference as intentional product
   behavior, intentional optimization, accidental drift, or unresolved.
4. If there is a reusable part, extract only that narrow mechanism into
   `rawsuite-base`. Keep product policy, performance-sensitive choices,
   editing state, persistence, UI interactions, and adapters in their owning
   app unless a shared implementation demonstrably meets both products'
   requirements.
5. Add shared-contract tests and product-specific correctness tests. Add
   representative benchmarks or performance regression checks where speed,
   throughput, memory, or output quality is part of the contract. Do not make
   both apps pass by weakening a product-specific assertion or benchmark.
6. If the proposed shared API forces one app to adopt the other's workload,
   quality bar, or performance tradeoffs, stop and redesign the API rather
   than changing either product's priorities as a side effect of reuse.

For example, `focus_point.rs`, `raw_preview.rs`, `export.rs`, `folder_tree.rs`,
`fullscreen.rs`, and `viewport.rs` must be assessed in each product's actual
workflow, including its workload and performance/quality targets. A shared
type or low-level helper may be useful even when the containing modules or
algorithms must remain distinct. Line-for-line convergence is not a migration
goal; shared contracts must preserve each consumer's declared behavior and
optimization requirements.

## Phased execution plan

### Phase 0 - Inventory, ownership, and decisions

1. Create a machine-readable inventory of tracked and ignored candidate files
   in Develop and Pick. Record path, type, size, hash, current consumer, tests,
   and whether the file is product-owned. For StarStacker, only screen known
   shared-asset or utility candidates; do not perform a full migration audit
   unless a specific lightweight candidate is found.
2. Compare candidate source files and APIs, not just filenames. Categorize each
   as:
   - identical and directly reusable;
   - conceptually shared but requiring a deliberate common API;
   - product-specific or intentionally divergent;
   - unknown pending owner/licensing review.
3. Identify the owner/maintainer of `rawsuite-base`, its visibility, licensing,
   release/tag policy, supported Rust toolchain, and supported platforms.
4. Decide how downstream projects consume base releases and how contributors
   work locally with a checked-out base repository. Avoid absolute machine
   paths and unpinned moving branches in committed manifests.
5. Record a migration matrix mapping each accepted source path to its new
   canonical path, downstream consumers, removal commit, and validation.

**Exit gate:** every first-wave file has an owner, license/rights status,
consumer list, API plan, and a fallback/rollback path.

### Phase 1 - Bootstrap `rawsuite-base`

1. Create the repository and minimal Cargo workspace with the chosen edition,
   `rust-version`, license, README, contribution rules, and CI.
2. Add CI for formatting, tests, documentation, and all-target checks on the
   platforms supported by consumers. Start with no unnecessary system GUI
   dependencies.
3. Configure stable versioning and immutable tags. Downstream applications
   must pin a release tag or commit, not follow `main`.
4. Document crate ownership and test-data handling, including artifact
   downloads, integrity verification, and fixture rights.
5. Define stable interfaces for shared build/test/package scripts and product
   profiles. Prototype thin caller wrappers without removing the current
   scripts.
6. Add reusable CI/release workflow entry points with least-privilege
   permissions, immutable versioning, and a documented product-profile schema.

**Exit gate:** the base repository builds and tests independently from all
consumer checkouts and has a reproducible release/tag process.

### Phase 2 - Pilot the shared icons

1. Move every generic UI SVG in the Develop and Pick icon sets into
   `rawsuite-base-assets`, including the six currently used only by Develop.
   Keep app icons, logos, and SVG test fixtures in their owning products.
2. Add an icon catalog test for unique names, valid SVG parsing, nonzero
   dimensions, and exact expected 59-icon generic UI catalog coverage.
3. Integrate the asset crate into one consumer first, while preserving its
   existing visual sizing/tinting/rendering behavior.
4. Run that consumer's workspace tests, all-target check, release build, and a
   GUI smoke test. Then integrate the second primary consumer. Consider
   StarStacker only if it can use the existing generic assets with negligible
   integration and dependency cost; otherwise leave it unchanged.
5. Remove the consumer's duplicate copies only after its base dependency is
   pinned and the integration checks pass.

**Exit gate:** consumers render the canonical assets with no visual or runtime
regression, and there is no duplicate copy of migrated common SVGs in those
consumers.

### Phase 3 - Extract shared code in small slices

1. Re-audit candidate modules and identify the smallest stable API that serves
   multiple products. Start with exact-parity app support (for example, the
   identical tray module) only if its platform behavior and ownership are
   confirmed.
2. For each extraction, move one concern at a time, add focused contract tests
   in the base crate, and retain thin product adapters if caller-facing APIs
   differ.
3. Treat icon rendering, generic widgets, logging, single-instance handling,
   updater code, and platform-shell integration as separate decisions. Never
   extract them as a bulk "app common" change.
4. Keep Develop's editing/document model, Pick's culling/grouping/video
   behavior, and StarStacker's star-trail algorithms in their product crates.
   There is no requirement to extract or otherwise reorganize StarStacker.
   Consider a StarStacker integration only for a small, self-contained item
   that already fits the base API and brings a clear benefit without expanding
   the tool's dependencies or maintenance burden.
5. For conceptually similar IO modules, compare semantics, formats, failure
   handling, metadata behavior, and tests before proposing a shared
   abstraction. If the abstraction makes either caller harder to understand,
   retain separate implementations.

**Exit gate for each slice:** base tests and all affected consumer tests/builds
pass; only that slice's duplicate implementation is removed; behavior remains
covered by tests in each consumer.

### Phase 4 - Curate and migrate shared test fixtures

1. Create a fixture catalog for Develop and Pick and classify each fixture by
   format, feature, size, sensitivity, license, source, and expected outputs.
   For StarStacker, only check whether a small existing fixture is already
   needed by a primary consumer; otherwise leave its data alone.
2. Identify genuinely cross-product fixtures, especially small deterministic
   files that exercise common parsers or asset handling. Move only those to
   `rawsuite-base/test-data`.
3. Keep app-specific Develop edit/AI references, Pick culling/video/format
   samples, and StarStacker output goldens local unless a second consumer is
   documented.
4. Replace any moved large binary with a smaller synthetic fixture where that
   preserves the test's purpose. Otherwise use LFS or an immutable artifact
   version with SHA-256 verification and a documented local/CI download step.
5. Add test helpers that resolve fixtures deterministically without depending
   on the current working directory. Make required vs optional network-backed
   tests explicit in test names and CI jobs.

**Exit gate:** ordinary CI remains bounded and reproducible; required tests
still run; no fixture is unlicensed, unexpectedly sensitive, silently missing,
or included in a production package.

### Phase 5 - Consumer release integration and cleanup

1. Update participating consumer manifests/lockfiles to a pinned base release
   where applicable. Develop and Pick are the planned participants;
   StarStacker is changed only if its optional integration is explicitly
   accepted.
2. Replace duplicate root build/test/package/source-archive logic with
   backwards-compatible thin wrappers that invoke the pinned common scripts.
   Preserve existing CLI flags and exit behavior or document intentional
   changes. Compare local and CI commands so they exercise equivalent checks.
3. Replace duplicated CI/release workflow bodies with caller workflows that
   invoke the reusable workflows in `rawsuite-base`. Unify common release
   stages (version resolution, verification, build orchestration, artifact
   collection, checksums, and publish) while retaining product profiles/hooks
   for each artifact matrix and platform-specific packaging.
4. Validate release parity per product: asset names/content, checksums,
   version/tag behavior, draft/prerelease flags, release notes, signing,
   installers, and failure/rollback paths. Develop AI/runtime assets and
   installer integration must remain intact; Pick's release outputs must
   remain intact. StarStacker is out of this gate unless it opts in.
5. Verify the cross-repository workflow can securely access the caller source
   and only the intended secrets/permissions; pin reusable workflow calls to
   immutable SHAs and test a release candidate without publishing a real
   release.
6. Add CI coverage that builds Develop and Pick against the pinned base
   version; add StarStacker only if it adopts a base package or workflow.
   Include a scheduled or pull-request compatibility job for base changes.
7. Remove duplicated scripts/workflow implementation only after all mandatory
   consumers pass. Leave documented thin caller wrappers and ensure no script,
   workflow, package, or documentation references removed paths.
8. Publish the base version first, then update consumers in separate,
   reviewable commits/PRs. Keep a rollback pin/commit until all product
   releases are verified.
9. Update ownership docs and the migration matrix; close only the migration
   tasks whose acceptance criteria are met.

### Phase 6 - Clean old LFS history for moved files

Do this only after the moved files are verified in `rawsuite-base`, all
consumers use the new source, and their tests/builds pass. If no LFS-tracked
files were moved, record this phase as not applicable.

1. Enumerate the exact moved LFS paths and all affected branches/tags/refs in
   each source repository. Confirm the base copies against the fixture
   manifest's checksums and ensure unrelated LFS assets are not in scope.
2. Create and verify a restorable mirror/backup of each source repository.
   Coordinate an approved maintenance window and notify contributors that
   rewriting published history will require them to re-clone or carefully
   reset their local branches.
3. Use a reviewed, path-scoped history rewrite to remove only the moved files
   from the source repositories' published refs. Do not rewrite history or
   force-push without explicit repository-owner approval.
4. Verify the rewritten refs no longer contain the moved paths or their LFS
   pointers, and that unrelated history and LFS-tracked files remain intact.
   Publish the updated refs and migration instructions during the agreed
   window.
5. Handle server-side LFS object deletion through the hosting provider's
   supported procedure, then verify storage/accounting actually reflects the
   cleanup. `git lfs prune` only removes eligible objects from a local
   working copy; do not treat it as remote cleanup.
6. Retain the verified backup until all consumers and contributors confirm
   the rewritten repositories are usable and the base copies remain valid.

**Exit gate:** each moved LFS path is accounted for in the base manifest, no
source ref retains an unwanted copy, remote LFS cleanup is confirmed where
supported, and a tested recovery backup is retained through the agreed period.

## Validation checklist

For each base release and consumer integration:

- `cargo fmt --all -- --check`
- `cargo test --workspace`
- `cargo check --workspace --all-targets`
- `cargo build --release --workspace`
- Run the equivalent commands for each affected consumer against the pinned
  base version.
- Run SVG catalog validation and verify shipped package contents do not
  include test-only data.
- For image/media fixtures, verify checksums and test outputs against the
  pre-migration baseline where the behavior is expected to remain unchanged.
- Perform GUI smoke tests for icon loading and platform-specific app support.
- Check clean/offline build behavior for tests that do not require optional
  large-fixture downloads.
- Confirm each consumer can roll back to its previous dependency pin without
  changing user data or migration state.

Develop and Pick are the mandatory integration set. Apply this checklist to
StarStacker only if its optional, low-cost integration is accepted.

## Risks and mitigations

| Risk | Mitigation |
| --- | --- |
| A shared API erases intentional product differences | Compare call sites and behavior first; retain product adapters or separate code |
| Git dependencies on a moving ref break reproducibility | Pin immutable tags/commits and commit consumer lockfile updates |
| Base crate pulls GUI/system dependencies into CLI or non-GUI builds | Keep asset data dependency-free; isolate optional UI/platform crates |
| Large fixtures inflate clones, CI, or release packages | Curate small fixtures; use LFS/artifacts with checksums for approved large data |
| Shared automation breaks product releases or changes artifacts | Keep per-product profiles/hooks; compare candidate artifacts and release metadata before cutover |
| Cross-repository reusable workflows lack access or receive excessive secrets | Pin immutable references, use least-privilege permissions, pass only required secrets, and test caller-repo checkout in a non-publishing run |
| Photo metadata or rights are accidentally published | Audit source/consent/license and strip sensitive metadata where appropriate |
| Partial rollout leaves two competing canonical copies | Use per-slice migration matrix and remove copies only after all consumers pass |
| New base releases regress one product | Test all consumers in CI and publish independently pinned base versions |

## Completion criteria

The migration is complete when:

1. `rawsuite-base` has documented ownership, licensing, versioning, and CI.
2. Every moved module, icon, and fixture has one canonical base location and
   an explicit set of consumers.
3. Participating consumer manifests use pinned, released base versions; no
   production build depends on a developer-specific local path. StarStacker
   need not participate.
4. Product-specific code/assets/data remain in their product repositories,
   with all exceptions documented.
5. Develop and Pick pass their relevant validation checklist, and all old
   references and duplicate migrated files are removed. If StarStacker opts in,
   its limited integration passes the same relevant checks; otherwise it stays
   unchanged.
6. For moved LFS files, the old source history and remote LFS objects are
   cleaned up through the coordinated process above, or the phase is documented
   as not applicable.
7. Local build/test/package/source-archive wrappers and GitHub release
   workflows resolve to the pinned common implementations, with product-specific
   artifacts and release behavior validated against the pre-migration baseline.
