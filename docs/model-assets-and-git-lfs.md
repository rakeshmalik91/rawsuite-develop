# Managing Large Model Assets with Git LFS

RawSuite: Develop stores large model weights and large RAW test assets with Git Large File Storage
(Git LFS). Git keeps a small pointer file in normal history; the binary contents live in GitHub's
LFS storage. The current assets are tracked by the root `.gitattributes` file:

```text
*.onnx
*.dng
```

For example, `resources/denoise-test/DSC09932-Enhanced-NR.dng` (~169 MB), the UPerNet semantic
segmentation model (~327 MB), and the Depth Anything V2 Small model (~47 MB,
`rawsuite-develop-app/resources/ai/depth-anything-v2-small.onnx`) are stored in LFS. The
application expects downloaded models at their documented paths and verifies each SHA-256 before
inference. A pointer-only checkout is not a usable model file or test DNG.

## Requirements

Install Git LFS on each development machine, then initialize its Git hooks:

```powershell
git lfs install
```

GitHub LFS storage and bandwidth are quota-limited according to the repository owner's plan. The
current model is about 327 MB; check the applicable per-file limit and account quota before adding
larger weights.

## Clone and Retrieve Models

With Git LFS installed, a normal clone downloads the tracked assets automatically. To retrieve
them explicitly after cloning or switching branches:

```powershell
git lfs pull origin main
git lfs ls-files
git lfs status
```

To clone without downloading large assets immediately, set `GIT_LFS_SKIP_SMUDGE=1` for the clone,
then run `git lfs pull` when the model is needed. Builds and tests that exercise inference require
the actual model contents, not the pointer.

## Add or Update a Model

Track a new model before committing it so Git creates an LFS pointer from the start:

```powershell
git lfs track "path/to/model.onnx"
git add .gitattributes "path/to/model.onnx"
git commit -m "chore: track model weights with git lfs"
```

For an already tracked model, replace the file, stage it, and commit normally. When updating a
model whose checksum is pinned in code, update the expected checksum and related provenance/license
notice, then run the relevant inference tests.

Verify that the asset is tracked and present locally:

```powershell
git lfs ls-files
git lfs status
Get-Item "path\to\model.onnx" | Select-Object Name,Length
Get-FileHash "path\to\model.onnx" -Algorithm SHA256
```

If `Get-Content` shows a short pointer containing
`version https://git-lfs.github.com/spec/v1` instead of binary model data, fetch the asset with
`git lfs pull`.

## Push Changes

The Git LFS pre-push hook normally uploads required LFS objects as part of `git push`. To upload
them explicitly first and then push the Git branch:

```powershell
git lfs push origin main
git push origin main
```

Use the correct remote and branch for your checkout. Check `git lfs status` before pushing; it
lists LFS objects that still need to reach the remote.

## Migrating a Model Already Committed as a Regular Git Blob

GitHub rejects regular Git blobs larger than its per-file limit (currently 100 MB). Adding an LFS
tracking rule does not convert an existing commit. If the oversized commit has **not** been pushed,
track the path and migrate the unpushed branch history:

```powershell
git lfs track "path/to/model.onnx"
git add .gitattributes
git lfs migrate import --include="path/to/model.onnx" --include-ref=refs/heads/main
git lfs ls-files
git lfs status
```

Migration rewrites commit IDs. Once it is verified, use the push commands above. If the regular
blob has already been pushed or other people have based work on those commits, coordinate before
rewriting published history; migration may require a force push and can disrupt collaborators.

## CI

GitHub Actions workflows that build or test model inference must fetch LFS assets during checkout:

```yaml
- uses: actions/checkout@v4
  with:
    lfs: true
```

Keep the model's revision, checksum, license, and provenance notice in sync with the tracked asset.
Do not commit model weights as ordinary Git blobs or replace a missing asset with a silent
download/fallback.
