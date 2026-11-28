#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

echo "=== 1. OpenTofu Format Check ==="
if command -v tofu >/dev/null 2>&1; then
  tofu -chdir="${ROOT_DIR}/terraform" fmt -check -recursive
  echo "[OK] OpenTofu files formatted."
else
  echo "[SKIP] tofu not found."
fi

echo "=== 2. Shell Script Syntax Check ==="
while IFS= read -r -d '' shfile; do
  bash -n "$shfile"
done < <(find "${ROOT_DIR}" -name '*.sh' -print0)
echo "[OK] All shell scripts pass bash -n."

echo "=== 3. YAML Syntax Validation ==="
if command -v yq >/dev/null 2>&1; then
  count=0
  while IFS= read -r -d '' yfile; do
    yq eval '.' "$yfile" >/dev/null
    count=$((count + 1))
  done < <(find "${ROOT_DIR}" \( -name '*.yaml' -o -name '*.yml' \) -not -path '*/.git/*' -print0)
  echo "[OK] Parsed ${count} YAML manifests cleanly via yq."
else
  python3 - <<PY
import pathlib, yaml
root = pathlib.Path("${ROOT_DIR}")
count = 0
for path in list(root.rglob("*.yaml")) + list(root.rglob("*.yml")):
    if ".git" in path.parts:
        continue
    with open(path, "r", encoding="utf-8") as f:
        list(yaml.safe_load_all(f))
    count += 1
print(f"[OK] Parsed {count} YAML manifests cleanly via PyYAML.")
PY
fi
