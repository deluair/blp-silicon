#!/usr/bin/env bash
# Keep Python assertions active even when the caller enables optimization.
unset PYTHONOPTIMIZE
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "=== Gate 1: Verify Pinned Primary-Source CSV & BLP1 Binary Manifest (Before Build) ==="
python3 - <<'PY'
import hashlib, json, pathlib, sys
root = pathlib.Path(".")
manifest = json.loads((root / "data" / "manifest.json").read_text())
for entry in manifest["files"] + manifest.get("generated_binaries", []):
    fp = root / entry["path"]
    if not fp.exists():
        sys.exit(f"FAIL: Missing manifest file {fp}")
    got = hashlib.sha256(fp.read_bytes()).hexdigest()
    if got != entry["sha256"]:
        sys.exit(f"FAIL: Manifest SHA-256 mismatch for {entry['path']}: {got} != {entry['sha256']}")
print(f"PASS: Verified {len(manifest['files'])} primary CSVs and {len(manifest.get('generated_binaries', []))} BLP1 binaries against pinned manifest.json")
PY

echo "=== Gate 2: Reproducible Raw ARM64+NEON Build (Matches Committed Binary + Bit-Exact Repeat) ==="
COMMITTED_SHA="$(shasum -a 256 dist/blp_arm64 | awk '{print $1}')"
PYTHONPATH=. python3 - <<'PY'
import pathlib, sys
from silicon.build_blp import build_blp_binary
info1 = build_blp_binary(pathlib.Path("/tmp/blp_verify_build_1"))
info2 = build_blp_binary(pathlib.Path("/tmp/blp_verify_build_2"))
if info1["sha256"] != info2["sha256"]:
    sys.exit(f"FAIL: Non-deterministic Mach-O build ({info1['sha256']} != {info2['sha256']})")
print(info1["sha256"])
PY
FRESH_SHA="$(shasum -a 256 /tmp/blp_verify_build_1 | awk '{print $1}')"
if [[ "$COMMITTED_SHA" != "$FRESH_SHA" ]]; then
  echo "FAIL: Committed dist/blp_arm64 ($COMMITTED_SHA) differs from fresh rebuild ($FRESH_SHA)"
  exit 1
fi
rm -f /tmp/blp_verify_build_1 /tmp/blp_verify_build_2
echo "PASS: dist/blp_arm64 matches fresh bit-exact rebuild (sha256=$COMMITTED_SHA, $(stat -f%z dist/blp_arm64) bytes)"

echo "=== Gate 3: Build All Three C Baselines (Scalar-libm, Vector-libm, NEON-Intrinsics) ==="
clang -O3 -mcpu=native -Wall -Wextra -Werror -lm -o baselines/c/blp_c baselines/c/blp_c.c
clang -O3 -mcpu=native -fveclib=Darwin_libsystem_m -DENGINE_NAME=\"c_veclib\" -Wall -Wextra -Werror -lm -o baselines/c/blp_c_veclib baselines/c/blp_c.c
clang -O3 -mcpu=native -Wall -Wextra -Werror -lm -o baselines/c/blp_c_simd baselines/c/blp_c_simd.c
echo "PASS: Built baselines/c/blp_c, blp_c_veclib, and blp_c_simd cleanly (-Wall -Wextra -Werror)"

echo "=== Gate 4: Binary Hygiene, Codesign, NEON Opcodes, Full Reg-31 & Path-Leak Audit ==="
python3 tests/test_binary_hygiene.py

echo "=== Gate 5: Class A Parity (8-Cand PyBLP + 3 C Baselines + NumPy), Math Precision & Bounds/NaN Tests ==="
uv run --python 3.12 --with pyblp --with numpy --with pandas python tests/test_parity.py

echo "=== Gate 6: Zero Hosted Workflows & Mandatory Ruff Lint ==="
if [[ -d ".github/workflows" ]] && [[ -n "$(ls -A .github/workflows 2>/dev/null)" ]]; then
  echo "FAIL: Hosted GitHub workflows found in .github/workflows"
  exit 1
fi
if command -v ruff >/dev/null 2>&1; then
  ruff check silicon scripts baselines tests
elif command -v uvx >/dev/null 2>&1; then
  uvx ruff check silicon scripts baselines tests
else
  echo "FAIL: Required linter 'ruff' (or 'uvx') not found on PATH"
  exit 1
fi
echo "ALL 6 VERIFICATION GATES PASSED."
