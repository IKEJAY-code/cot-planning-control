#!/usr/bin/env python3
"""Unpack downloaded Hugging Face archives into a local ``ARTIFACT_ROOT`` tree.

Reconstructs the exact external directory hierarchy expected by ``model-v2``,
``scripts/validation/validate_model_v2_*.py``, ``scripts/activation_v3/audit_v5_run.py``,
and ``scripts/figures/builders/build_*.py`` from the companion Hugging Face dataset
archives in ``data_local/``:

  - ``nmi_model_and_probe_results.zip`` -> ``$ARTIFACT_ROOT/model-v2-*``
  - ``nmi_fixed_k_robustness_results.zip`` -> ``$ARTIFACT_ROOT/model-v2-fixed-*``
  - ``nmi_raw_trajectories.zip`` (with ``--with-behavior``) ->
      ``$ARTIFACT_ROOT/baseline-v1/behavior/{cot,nocot}/{model_key}.jsonl``,
      ``$ARTIFACT_ROOT/baseline-v1/checksums/behavior.sha256`` (verified against
      the frozen ``baseline-v1.yaml`` digest), and
      ``$ARTIFACT_ROOT/baseline-v1/model_inputs/moa_adapter/{model_key}_v1/``.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import shutil
import sys
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

FROZEN_BEHAVIOR_MANIFEST_SHA256 = (
    "4ecde5cc48410441e38dea36504a44952368056ad6c036cdc962078c44ffcb4d"
)

MODEL_DISPLAY = {
    "qwen3_14b": "Qwen3-14B",
    "gemma4_12b": "Gemma4-12B",
    "glm47_flash": "GLM-4.7-Flash",
    "qwen35_35b_a3b": "Qwen3.5-35B-A3B",
}
COND_DISPLAY = {"cot": "CoT", "nocot": "NoCoT"}


def _extract_zip_strip_top(zip_path: Path, prefix: str, dest_root: Path) -> int:
    if not zip_path.exists():
        raise FileNotFoundError(
            f"Missing archive {zip_path}. Run `python scripts/download_hf_data.py` first."
        )
    count = 0
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            if member.is_dir():
                continue
            rel = member.filename
            if rel.startswith(prefix):
                rel = rel[len(prefix) :]
            rel = rel.lstrip("/")
            if not rel:
                continue
            out_path = (dest_root / rel).resolve()
            if not str(out_path).startswith(str(dest_root.resolve())):
                raise ValueError(f"Unsafe zip member path: {member.filename}")
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(member, "r") as src, out_path.open("wb") as dst:
                shutil.copyfileobj(src, dst, length=1024 * 1024)
            count += 1
    return count


def _unpack_behavior_and_moa(
    raw_zip: Path, artifact_root: Path, *, build_moa_tables: bool
) -> None:
    if not raw_zip.exists():
        raise FileNotFoundError(
            f"Missing archive {raw_zip}. Run `python scripts/download_hf_data.py` (without --figures-only) first."
        )
    baseline_root = artifact_root / "baseline-v1"
    behavior_root = baseline_root / "behavior"
    checksum_root = baseline_root / "checksums"
    behavior_root.mkdir(parents=True, exist_ok=True)
    checksum_root.mkdir(parents=True, exist_ok=True)

    manifest_rows: list[tuple[str, str]] = []
    extracted_paths: list[tuple[str, str, Path]] = []

    with zipfile.ZipFile(raw_zip, "r") as zf:
        gz_entries = sorted(n for n in zf.namelist() if n.endswith(".jsonl.gz"))
        if len(gz_entries) != 8:
            raise RuntimeError(f"Expected 8 .jsonl.gz trajectories in {raw_zip}, got {len(gz_entries)}")
        for entry in gz_entries:
            rel_no_gz = entry.removeprefix("nmi_raw_trajectories/").removesuffix(".gz").lstrip("/")
            parts = Path(rel_no_gz).parts
            if len(parts) != 2:
                raise ValueError(f"Unexpected trajectory path inside archive: {entry}")
            condition, filename = parts
            model_key = Path(filename).stem
            out_jsonl = behavior_root / condition / filename
            out_jsonl.parent.mkdir(parents=True, exist_ok=True)

            digest = hashlib.sha256()
            with zf.open(entry, "r") as raw_stream, gzip.GzipFile(fileobj=raw_stream) as gz_stream, out_jsonl.open("wb") as dst:
                while chunk := gz_stream.read(4 * 1024 * 1024):
                    digest.update(chunk)
                    dst.write(chunk)
            rel_manifest = f"./{condition}/{filename}"
            manifest_rows.append((rel_manifest, f"{digest.hexdigest()}  {rel_manifest}\n"))
            extracted_paths.append((model_key, condition, out_jsonl))
            print(f"  [OK] {out_jsonl.relative_to(artifact_root)} (sha256={digest.hexdigest()[:12]}...)")

    manifest_rows.sort(key=lambda item: item[0])
    manifest_bytes = "".join(line for _, line in manifest_rows).encode("utf-8")
    manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()
    if manifest_sha != FROZEN_BEHAVIOR_MANIFEST_SHA256:
        raise RuntimeError(
            "baseline-v1 behavior.sha256 digest mismatch: "
            f"expected {FROZEN_BEHAVIOR_MANIFEST_SHA256}, got {manifest_sha}"
        )
    behavior_sha_path = checksum_root / "behavior.sha256"
    behavior_sha_path.write_bytes(manifest_bytes)
    (checksum_root / "behavior.sha256.digest").write_text(
        f"{manifest_sha}  behavior.sha256\n", encoding="utf-8"
    )
    print(f"  [VERIFIED] baseline-v1/checksums/behavior.sha256 == {manifest_sha}")

    if build_moa_tables:
        from reversal_llm.moa_adapter import convert_jsonl_to_moa_tables

        for model_key, condition, jsonl_path in extracted_paths:
            out_dir = baseline_root / "model_inputs" / "moa_adapter" / f"{model_key}_v1"
            stem = f"{model_key}_{condition}"
            convert_jsonl_to_moa_tables(
                jsonl_path,
                model=MODEL_DISPLAY[model_key],
                condition=COND_DISPLAY[condition],
                out_dir=out_dir,
                stem=stem,
            )
        print("  [OK] Generated 8 MoA-HMM trial tables under baseline-v1/model_inputs/moa_adapter/")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=REPO_ROOT / "data_local",
        help="Directory containing downloaded Hugging Face archives (default: ./data_local)",
    )
    parser.add_argument(
        "--artifact-root",
        type=Path,
        default=REPO_ROOT / "artifacts_local",
        help="Destination ARTIFACT_ROOT directory (default: ./artifacts_local)",
    )
    parser.add_argument(
        "--with-behavior",
        action="store_true",
        help=(
            "Also decompress all 8 raw JSONL trajectories (~14 GB uncompressed), "
            "verify frozen baseline-v1 behavior checksums, and build MoA trial CSVs."
        ),
    )
    parser.add_argument(
        "--skip-fixed-k",
        action="store_true",
        help="Skip unpacking nmi_fixed_k_robustness_results.zip.",
    )
    args = parser.parse_args()

    data_dir = args.data_dir.resolve()
    artifact_root = args.artifact_root.resolve()
    artifact_root.mkdir(parents=True, exist_ok=True)

    model_zip = data_dir / "nmi_model_and_probe_results.zip"
    print(f"[1/3] Unpacking {model_zip.name} -> {artifact_root} ...")
    n_model = _extract_zip_strip_top(model_zip, "nmi_model_and_probe_results/", artifact_root)
    print(f"  [OK] Extracted {n_model} files from {model_zip.name}")

    if not args.skip_fixed_k:
        fixed_zip = data_dir / "nmi_fixed_k_robustness_results.zip"
        if fixed_zip.exists():
            print(f"[2/3] Unpacking {fixed_zip.name} -> {artifact_root} ...")
            n_fixed = _extract_zip_strip_top(
                fixed_zip, "nmi_fixed_k_robustness_results/", artifact_root
            )
            print(f"  [OK] Extracted {n_fixed} files from {fixed_zip.name}")
        else:
            print(f"[2/3] Skipping {fixed_zip.name} (not present in {data_dir})")

    if args.with_behavior:
        raw_zip = data_dir / "nmi_raw_trajectories.zip"
        print(f"[3/3] Decompressing {raw_zip.name} -> {artifact_root / 'baseline-v1'} ...")
        _unpack_behavior_and_moa(raw_zip, artifact_root, build_moa_tables=True)
    else:
        print("[3/3] Skipping raw 14 GB JSONL decompression (pass --with-behavior to include).")

    print(f"\nDone. Export before running upstream validators/refits:\n  export ARTIFACT_ROOT={artifact_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
