#!/usr/bin/env python3
"""Read release-config.yml and drive local and CI release builds/packaging.

Uses only the Python 3 standard library so it works identically on Windows,
Linux, and macOS without installing PyYAML.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import xml.sax.saxutils as saxutils
from pathlib import Path
from typing import Dict, List, Set, Tuple

# Feature key in release-config.yml -> Cargo feature name in rawsuite-develop-app
FEATURE_TO_CARGO: Dict[str, str] = {
    "ai_denoise": "ai-denoise",
    "ai_sharpen": "ai-sharpen",
    "ai_lens_blur": "ai-lens-blur",
    "ai_masking": "ai-masking",
    "ai_upscale": "ai-upscale",
}

# Model key in release-config.yml -> metadata
MODEL_SPECS: Dict[str, dict] = {
    "ivme-denoise-v1": {
        "features": ["ai_denoise"],
        "files": ["ivme-denoise-v1.onnx"],
        "licenses": ["MODEL-LICENSE-APACHE-2.0.txt", "MODEL-NOTICE.txt"],
    },
    "scunet-gan": {
        "features": ["ai_denoise", "ai_sharpen"],
        "files": ["scunet-gan.onnx"],
        "licenses": ["MODEL-LICENSE-APACHE-2.0.txt", "SCUNET-NOTICE.txt"],
    },
    "scunet-psnr": {
        "features": ["ai_denoise"],
        "files": ["scunet-psnr.onnx"],
        "licenses": ["MODEL-LICENSE-APACHE-2.0.txt", "SCUNET-NOTICE.txt"],
    },
    "nafnet-sidd-width64": {
        "features": ["ai_denoise"],
        "files": ["nafnet-sidd-width64.onnx"],
        "licenses": ["NAFNET-DEBLUR-LICENSE.txt", "NAFNET-REDS-SIDD-NOTICE.txt"],
    },
    "deblurring-nafnet-2025may": {
        "features": ["ai_sharpen"],
        "files": ["deblurring-nafnet-2025may.onnx"],
        "licenses": ["NAFNET-DEBLUR-LICENSE.txt"],
    },
    "nafnet-reds-width64": {
        "features": ["ai_sharpen"],
        "files": ["nafnet-reds-width64.onnx"],
        "licenses": ["NAFNET-DEBLUR-LICENSE.txt", "NAFNET-REDS-SIDD-NOTICE.txt"],
    },
    "restormer-defocus": {
        "features": ["ai_sharpen"],
        "files": ["restormer-defocus.onnx"],
        "licenses": ["RESTORMER-LICENSE.txt"],
    },
    "restormer-motion": {
        "features": ["ai_sharpen"],
        "files": ["restormer-motion.onnx"],
        "licenses": ["RESTORMER-LICENSE.txt"],
    },
    "depth-anything-v2-small": {
        "features": ["ai_lens_blur"],
        "files": ["depth-anything-v2-small.onnx"],
        "licenses": ["MODEL-LICENSE-APACHE-2.0.txt", "DEPTH-ANYTHING-V2-NOTICE.txt"],
    },
    "depth-anything-v2-base": {
        "features": ["ai_lens_blur"],
        "files": ["depth-anything-v2-base.onnx"],
        "licenses": ["DEPTH-ANYTHING-V2-BASE-LICENSE.txt", "DEPTH-ANYTHING-V2-BASE-NOTICE.txt"],
    },
    "da3_base": {
        "features": ["ai_lens_blur"],
        "files": ["da3_base.onnx", "da3_base.onnx.data"],
        "licenses": ["MODEL-LICENSE-APACHE-2.0.txt", "DEPTH-ANYTHING-V3-BASE-NOTICE.txt"],
    },
    "depth-pro-q4f16": {
        "features": ["ai_lens_blur"],
        "files": ["depth-pro-q4f16.onnx"],
        "licenses": ["DEPTH-PRO-LICENSE.txt", "DEPTH-PRO-NOTICE.txt"],
    },
    "mobile-sam": {
        "features": ["ai_masking"],
        "files": ["mobile-sam-encoder.onnx", "mobile-sam-decoder.onnx"],
        "licenses": ["MOBILE-SAM-LICENSE.txt"],
    },
    "upernet-ade20k-swin-small": {
        "features": ["ai_masking"],
        "files": ["upernet-ade20k-swin-small.onnx"],
        "licenses": ["UPERNET-ADE20K-LICENSE.txt", "UPERNET-ADE20K-NOTICE.txt"],
    },
    "swin2sr-lightweight-x2": {
        "features": ["ai_upscale"],
        "files": ["swin2sr-lightweight-x2.onnx"],
        "licenses": ["MODEL-LICENSE-APACHE-2.0.txt", "SWIN2SR-NOTICE.txt"],
    },
}

ORT_FILES_BY_PLATFORM: Dict[str, List[str]] = {
    "windows": ["onnxruntime.dll", "onnxruntime_providers_shared.dll"],
    "linux": ["libonnxruntime.so"],
    "macos": ["libonnxruntime.dylib"],
}

ORT_LICENSES: List[str] = [
    "ONNXRUNTIME-LICENSE.txt",
    "ONNXRUNTIME-THIRD-PARTY-NOTICES.txt",
]


def parse_simple_yaml(path: Path) -> Tuple[Dict[str, bool], Dict[str, bool]]:
    """Parse the two-section boolean YAML (features: / models:)."""
    if not path.is_file():
        raise SystemExit(f"Release config not found: {path}")

    sections: Dict[str, Dict[str, bool]] = {"features": {}, "models": {}}
    current: str | None = None

    for raw_line in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        if line.endswith(":") and ":" not in line[:-1]:
            key = line[:-1].strip()
            if key not in sections:
                raise SystemExit(f"Unknown section '{key}' in {path}")
            current = key
            continue
        if ":" not in line or current is None:
            raise SystemExit(f"Invalid line in {path}: {raw_line!r}")
        k, v = line.split(":", 1)
        k = k.strip()
        v = v.strip().lower()
        if v in ("true", "yes", "on", "1"):
            sections[current][k] = True
        elif v in ("false", "no", "off", "0"):
            sections[current][k] = False
        else:
            raise SystemExit(f"Invalid boolean value for '{current}.{k}' in {path}: {v!r}")

    for k in sections["features"]:
        if k not in FEATURE_TO_CARGO:
            raise SystemExit(f"Unknown feature '{k}' in {path}")
    for k in sections["models"]:
        if k not in MODEL_SPECS:
            raise SystemExit(f"Unknown model '{k}' in {path}")

    # Default any omitted entries to True for backwards compatibility.
    features = {k: sections["features"].get(k, True) for k in FEATURE_TO_CARGO}
    models = {k: sections["models"].get(k, True) for k in MODEL_SPECS}
    return features, models


def active_models_and_files(
    features: Dict[str, bool],
    models: Dict[str, bool],
    platform: str,
) -> Tuple[List[str], List[str], List[str]]:
    """Return (enabled_model_ids, model_and_ort_files, license_files)."""
    enabled_models: List[str] = []
    files: Set[str] = set()
    licenses: Set[str] = set()

    for model_id, spec in MODEL_SPECS.items():
        if not models.get(model_id, False):
            continue
        if not any(features.get(f, False) for f in spec["features"]):
            continue
        enabled_models.append(model_id)
        files.update(spec["files"])
        licenses.update(spec["licenses"])

    if enabled_models:
        files.update(ORT_FILES_BY_PLATFORM.get(platform, []))
        licenses.update(ORT_LICENSES)

    return enabled_models, sorted(files), sorted(licenses)


def cargo_features_csv(features: Dict[str, bool]) -> str:
    return ",".join(
        cargo_name
        for key, cargo_name in FEATURE_TO_CARGO.items()
        if features.get(key, False)
    )


def detect_default_platform() -> str:
    if sys.platform.startswith("win"):
        return "windows"
    if sys.platform == "darwin":
        return "macos"
    return "linux"


def cmd_env(args: argparse.Namespace) -> None:
    features, models = parse_simple_yaml(Path(args.config))
    enabled_models, files, licenses = active_models_and_files(
        features, models, args.platform
    )
    cargo_feats = cargo_features_csv(features)
    has_ai = "true" if enabled_models else "false"
    if args.format == "github":
        print(f"cargo_features={cargo_feats}")
        print(f"has_any_ai={has_ai}")
        print(f"enabled_models={','.join(enabled_models)}")
        print(f"model_file_count={len(files) + len(licenses)}")
    elif args.format == "json":
        print(
            json.dumps(
                {
                    "features": features,
                    "models": models,
                    "cargo_features": cargo_feats,
                    "enabled_models": enabled_models,
                    "has_any_ai": bool(enabled_models),
                    "files": sorted(set(files) | set(licenses)),
                },
                indent=2,
            )
        )
    else:
        print(cargo_feats)


def cmd_stage(args: argparse.Namespace) -> None:
    repo = Path(args.repo).resolve()
    config_path = Path(args.config).resolve()
    out_dir = Path(args.out).resolve()
    ai_src = repo / "rawsuite-develop-app" / "resources" / "ai"

    features, models = parse_simple_yaml(config_path)
    enabled_models, files, licenses = active_models_and_files(
        features, models, args.platform
    )

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    staged = sorted(set(files) | set(licenses))
    total_bytes = 0
    missing: List[str] = []

    for name in staged:
        src = ai_src / name
        if not src.is_file():
            missing.append(name)
            continue
        dst = out_dir / name
        if args.hardlink:
            try:
                os.link(src, dst)
            except OSError:
                shutil.copy2(src, dst)
        else:
            shutil.copy2(src, dst)
        total_bytes += src.stat().st_size

    if missing:
        raise SystemExit(
            f"Missing required AI asset(s) in {ai_src}: {', '.join(missing)}"
        )

    total_mb = total_bytes / (1024 * 1024)
    print(
        f"Staged {len(staged)} AI asset file(s) ({total_mb:.1f} MB) "
        f"for {len(enabled_models)} model(s) into {out_dir}"
    )
    if enabled_models:
        print(f"  Models:   {', '.join(enabled_models)}")
    else:
        print("  Models:   (none)")
    cargo_feats = cargo_features_csv(features)
    print(f"  Features: {cargo_feats or '(none)'}")


def cmd_wix_ai_fragment(args: argparse.Namespace) -> None:
    ai_dir = Path(args.ai_dir).resolve()
    out_file = Path(args.out).resolve()
    if not ai_dir.is_dir():
        raise SystemExit(f"AI stage directory does not exist: {ai_dir}")

    files = sorted(p for p in ai_dir.iterdir() if p.is_file())
    lines: List[str] = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<Wix xmlns="http://schemas.microsoft.com/wix/2006/wi">',
        "  <Fragment>",
        '    <DirectoryRef Id="AiDir">',
        '      <Component Id="AiResources" Guid="{B052F0FC-BB30-4FDD-A6DE-C84A6641E61B}" Win64="yes">',
        '        <RegistryValue Root="HKCU" Key="Software\\RawSuiteDevelop" Name="AiInstalled" Type="string" Value="1" KeyPath="yes" />',
    ]
    for idx, p in enumerate(files):
        name_attr = saxutils.quoteattr(p.name)
        src_attr = saxutils.quoteattr(f"$(var.AiDir)\\{p.name}")
        lines.append(
            f'        <File Id="AiFile{idx:02d}" Name={name_attr} Source={src_attr} Checksum="yes" />'
        )
    lines.extend(
        [
            '        <RemoveFolder Id="RemoveAiDirFolder" Directory="AiDir" On="uninstall" />',
            '        <RemoveFolder Id="RemoveResourcesDirFolder" Directory="ResourcesDir" On="uninstall" />',
            "      </Component>",
            "    </DirectoryRef>",
            "  </Fragment>",
            "</Wix>",
            "",
        ]
    )
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text("\n".join(lines), encoding="utf-8")
    print(f"Generated WiX AI fragment with {len(files)} file(s): {out_file}")


def cmd_summary(args: argparse.Namespace) -> None:
    repo = Path(args.repo).resolve()
    ai_src = repo / "rawsuite-develop-app" / "resources" / "ai"
    features, models = parse_simple_yaml(Path(args.config))
    enabled_models, files, licenses = active_models_and_files(
        features, models, args.platform
    )
    total_bytes = 0
    for name in sorted(set(files) | set(licenses)):
        p = ai_src / name
        if p.is_file():
            total_bytes += p.stat().st_size

    print("Features:")
    for k, enabled in features.items():
        status = "ON " if enabled else "OFF"
        print(f"  [{status}] {k} -> {FEATURE_TO_CARGO[k]}")
    print("Models:")
    for k, enabled in models.items():
        spec = MODEL_SPECS[k]
        feat_on = any(features.get(f, False) for f in spec["features"])
        if enabled and feat_on:
            status = "ON "
        elif enabled and not feat_on:
            status = "SKP"  # enabled in models: but parent feature is disabled
        else:
            status = "OFF"
        print(f"  [{status}] {k}")
    print(f"Cargo features: {cargo_features_csv(features) or '(none)'}")
    print(
        f"Estimated staged AI assets ({args.platform}): "
        f"{len(files) + len(licenses)} files, {total_bytes / (1024 * 1024):.1f} MB"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="RawSuite: Develop release config tool")
    parser.add_argument(
        "--config",
        default="release-config.yml",
        help="Path to release-config.yml (default: release-config.yml)",
    )
    parser.add_argument(
        "--platform",
        choices=["windows", "linux", "macos"],
        default=detect_default_platform(),
        help="Target platform for ONNX Runtime binaries",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_env = sub.add_parser("env", help="Emit resolved config values")
    p_env.add_argument(
        "--format",
        choices=["cargo-features", "github", "json"],
        default="cargo-features",
    )
    p_env.set_defaults(func=cmd_env)

    p_stage = sub.add_parser("stage", help="Copy enabled AI assets to an output directory")
    p_stage.add_argument("--repo", default=".")
    p_stage.add_argument("--out", required=True)
    p_stage.add_argument("--hardlink", action="store_true")
    p_stage.set_defaults(func=cmd_stage)

    p_wix = sub.add_parser("wix-ai-fragment", help="Generate WiX v3 fragment for staged AI files")
    p_wix.add_argument("--ai-dir", required=True)
    p_wix.add_argument("--out", required=True)
    p_wix.set_defaults(func=cmd_wix_ai_fragment)

    p_sum = sub.add_parser("summary", help="Print a summary of enabled features/models and size")
    p_sum.add_argument("--repo", default=".")
    p_sum.set_defaults(func=cmd_summary)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
