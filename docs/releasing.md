# Releasing RawSuite: Develop

This guide covers building, packaging, and publishing a release of **RawSuite: Develop** to GitHub Releases.

## 1. Pre-Release Checks

Run workspace lint, tests, and target checks before tagging a release:

```powershell
.\run-all-tests.bat
cargo fmt --check
cargo check --workspace --all-targets
```

## 2. Bump Version & Commit

1. Update `version = "X.Y.Z"` in `rawsuite-develop-app/Cargo.toml` (and workspace crates if needed).
2. Verify all bundled `.onnx` models and licenses in `rawsuite-develop-app/resources/ai/` are tracked by Git LFS (`git lfs ls-files`).
3. Commit the version bump:
   ```powershell
   git add -A
   git commit -m "chore: bump version to vX.Y.Z"
   ```

## 3. Build & Package Release Zip

Run [package-release.bat](../package-release.bat) from the repository root:

```powershell
# Defaults to today's date (YYYY.MM.DD), builds --release, and creates zip + checksums.txt
.\package-release.bat

# Or specify a version explicitly / skip rebuild if target\release is already up to date
.\package-release.bat 2026.12.07
.\package-release.bat --skip-build

# Optionally delete all older releases after publishing (off by default):
# lists the older local zips and GitHub releases by name, then asks for confirmation ([y/N])
.\package-release.bat --remove-older-releases
```

With `--remove-older-releases`, after the new release is packaged (and published, unless `--no-publish` is also used) the script lists every older release — local `rawsuite-develop-v*-win64.zip` files in `target\release\dist\` and, when publishing, all other GitHub releases — and prompts for confirmation before deleting anything. Confirming (`y`) deletes the local zips and deletes each older GitHub release together with its tag (`gh release delete --cleanup-tag`, plus the local tag) for `rakeshmalik91/rawsuite-develop`; the current version is always kept. With `--no-publish` only the local zips are cleaned up. Anything other than `y`/`yes` (including just pressing Enter) skips the cleanup.

Outputs are written to `target\release\dist\`:
- `rawsuite-develop-v<version>-win64.zip` (~`1.15 GB`, under GitHub Releases' 2 GB per-asset limit; includes `rawsuite-develop.exe`, `rawsuite-develop-cli.exe`, `resources/ai/*` ONNX Runtime DLLs + `.onnx` models + notices, `README.md` from `packaging/README.md`, `LICENSE`)
- `rawsuite-develop-v<version>-win64.msi` (per-user MSI installer, see below)
- `checksums.txt` (SHA-256 checksums)

### Windows MSI installer

When WiX Toolset v3 (`light.exe`) is found — via `%WIX%\bin`, `%LOCALAPPDATA%\WiX\v3.14\bin`, `C:\Program Files (x86)\WiX Toolset v3.14\bin`, or `PATH` — the script also builds `rawsuite-develop-v<version>-win64.msi` from [`installer/rawsuite-develop.wxs`](../installer/rawsuite-develop.wxs) and attaches it to the GitHub release. Pass `--no-msi` to skip the MSI build. If WiX is not found, the script downloads the portable WiX v3.14 binaries from GitHub into `%LOCALAPPDATA%\RawSuite\tools\wix314` (one-time) and uses them; only if that also fails does it warn and continue with the zip only.

The MSI is a per-user install (no elevation) into `%LOCALAPPDATA%\RawSuiteDevelop` with a Start Menu shortcut, and includes the CLI executable and the `resources\ai\` models (the WiX source lists every file currently in that folder — extend it when AI assets change). Its feature tree lets the user choose **File type associations** and **Explorer context menu** features; both can be re-toggled later in the app's Settings. Date versions map to MSI ProductVersions as `(year-2000).month.day` (MSI major versions must be < 256); the full version string is recorded in the `InstallVersion` registry value the in-app updater reads. Update checks use the unauthenticated GitHub API when the repo is public and fall back to the authenticated GitHub CLI (`gh auth login`) for private repos.

### Signing the MSI

`package-release.bat` signs the MSI via [`installer/sign-msi.ps1`](../installer/sign-msi.ps1) (`signtool` is auto-downloaded from the `Microsoft.Windows.SDK.BuildTools` NuGet package into `%LOCALAPPDATA%\RawSuite\tools\sdkbuildtools` when not installed), so Windows shows a publisher instead of "Unknown publisher". By default it uses a self-signed `CN=RawSuite` certificate created in the CurrentUser store (10-year validity) — that names the publisher in signature details but does not build SmartScreen reputation. For trusted SmartScreen behavior, set `RAWSUITE_SIGN_PFX`/`RAWSUITE_SIGN_PASSWORD` (CA-issued code-signing certificate) or `RAWSUITE_SIGN_THUMBPRINT` before running the script. Signing is mandatory by default: if signing fails, the release fails instead of uploading an unsigned MSI (set `RAWSUITE_ALLOW_UNSIGNED_MSI=1` to downgrade signing failures to warnings, e.g. on offline machines).

> **SmartScreen note:** a self-signed certificate does **not** remove the "Windows protected your PC" SmartScreen prompt — it still shows "Unknown publisher" because the certificate chain is untrusted (verified against the 2026.12.13 release). Removing that prompt requires a CA-issued code-signing certificate (EV certificates skip SmartScreen immediately; OV certificates build reputation over time) — set `RAWSUITE_SIGN_PFX`/`RAWSUITE_SIGN_PASSWORD` or `RAWSUITE_SIGN_THUMBPRINT` as above. As an interim step for a specific build, its hash can be submitted for reputation review via the Microsoft Security Intelligence submission portal: https://www.microsoft.com/en-us/wdsi/filesubmission

## 4. Push & Publish to GitHub Releases

### Option A: GitHub CLI (`gh`)

Install and authenticate `gh` once if not already set up:

```powershell
winget install GitHub.cli
gh auth login
```

Push `main` (including Git LFS objects) and publish the release:

```powershell
git push origin main
gh release create 2026.12.07 `
  --repo rakeshmalik91/rawsuite-develop `
  --title "rawsuite-develop2026.12.07" `
  --generate-notes `
  target\release\dist\rawsuite-develop-v2026.12.07-win64.zip `
  target\release\dist\checksums.txt
```

> [!NOTE]
> Release tags/versions use `YYYY.MM.DD` and release titles use `<app-name>-YYYY.MM.DD`. If you rewrote local history with `git lfs migrate`, use `git push --force-with-lease origin main` once to update the remote branch.

### Option B: GitHub Web UI

1. Push your branch and tag (`git tag 2026.12.07; git push origin main 2026.12.07`).
2. Open **Releases → Draft a new release** on GitHub, select the `2026.12.07` tag, set title `rawsuite-develop2026.12.07`, attach `rawsuite-develop-v2026.12.07-win64.zip` and `checksums.txt`, and publish.

## 5. Automated Multi-Platform Releases (GitHub Actions)

The [`.github/workflows/release.yml`](../.github/workflows/release.yml) workflow builds, verifies, packages, and publishes releases for all three platforms directly to GitHub Releases (skipping intermediate GitHub Actions artifact staging for the ~1.1 GB packages and caching `.git/lfs` + ONNX Runtime):

- **Windows (`x86_64`)**: `rawsuite-develop-v<version>-win64.zip`, `rawsuite-develop-v<version>-win64.msi`
- **Linux (`x86_64`)**: `rawsuite-develop-v<version>-linux-x64.tar.gz`, `rawsuite-develop-v<version>-linux-amd64.deb`, `rawsuite-develop-v<version>-linux-x64.AppImage`
- **macOS (`arm64`)**: `rawsuite-develop-v<version>-macos-arm64.tar.gz`, `rawsuite-develop-v<version>-macos-arm64.dmg`
- **Checksums**: combined `checksums.txt`

Trigger it from **Actions → Release → Run workflow** (defaults to today's UTC `YYYY.MM.DD` and replaces any existing release/tag of the same version) or by pushing a dotted numeric tag such as `2026.12.15`.
