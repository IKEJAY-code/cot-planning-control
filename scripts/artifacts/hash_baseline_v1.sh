#!/usr/bin/env bash
set -euo pipefail

artifact_root="${ARTIFACT_ROOT:?Set ARTIFACT_ROOT to the project artifact root}"
baseline_root="${artifact_root}/baseline-v1"
checksum_root="${baseline_root}/checksums"
max_jobs="${ARTIFACT_HASH_JOBS:-3}"
mkdir -p "${checksum_root}"

collections=(
  behavior
  model_inputs/moa_adapter
  activations/qwen3_14b_cot
  activations/qwen3_14b_nocot
  activations/gemma4_12b_cot
  activations/gemma4_12b_nocot
  activations/glm47_flash_cot
  activations/glm47_flash_nocot
  activations/qwen35_35b_a3b_cot
  activations/qwen35_35b_a3b_nocot
)

hash_collection() {
  local collection="$1"
  local source_path="${baseline_root}/${collection}"
  local safe_name="${collection//\//__}"
  local checksum_file="${checksum_root}/${safe_name}.sha256"
  local temporary_file="${checksum_file}.tmp.${BASHPID}"

  if [[ -s "${checksum_file}" && -s "${checksum_file}.digest" ]]; then
    echo "Skipping completed ${collection}"
    return 0
  fi

  if [[ ! -e "${source_path}" ]]; then
    echo "Missing collection: ${source_path}" >&2
    return 1
  fi

  trap 'mv "${temporary_file}" "${temporary_file}.interrupted" 2>/dev/null || true' EXIT
  echo "Hashing ${collection}"
  (
    cd "${source_path}"
    find -L . -type f -print0 \
      | LC_ALL=C sort -z \
      | xargs -0 sha256sum
  ) > "${temporary_file}"
  mv "${temporary_file}" "${checksum_file}"
  trap - EXIT
  (
    cd "${checksum_root}"
    sha256sum "${safe_name}.sha256" > "${safe_name}.sha256.digest"
  )
  echo "Completed ${collection}"
}

for collection in "${collections[@]}"; do
  while (( "$(jobs -rp | wc -l)" >= max_jobs )); do
    wait -n
  done
  hash_collection "${collection}" &
done
wait

echo "Checksum manifests written to ${checksum_root}"
