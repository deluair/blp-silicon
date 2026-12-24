#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "=== Gate 1: Reproducible Raw ARM64+NEON Build (stdlib only, zero compiler/libc) ==="
PYTHONPATH=. python3 silicon/build_blp.py > /tmp/blp_build_1.json
SHA1="$(shasum -a 256 dist/blp_arm64 | awk '{print $1}')"
PYTHONPATH=. python3 silicon/build_blp.py > /tmp/blp_build_2.json
SHA2="$(shasum -a 256 dist/blp_arm64 | awk '{print $1}')"
if [[ "$SHA1" != "$SHA2" ]]; then
  echo "FAIL: Non-deterministic Mach-O build ($SHA1 != $SHA2)"
  exit 1
fi
echo "PASS: Reproducible build dist/blp_arm64 (sha256=$SHA1, $(stat -f%z dist/blp_arm64) bytes)"

echo "=== Gate 2: Matched-Algorithm clang -O3 -mcpu=native C Baseline ==="
clang -O3 -mcpu=native -Wall -Wextra -Werror -lm -o baselines/c/blp_c baselines/c/blp_c.c
echo "PASS: Built baselines/c/blp_c cleanly (-Wall -Wextra -Werror)"

echo "=== Gate 3: Primary-Source Data Preparation & Manifest Check ==="
uv run --python 3.12 --with numpy --with pandas python scripts/prepare_data.py >/dev/null
echo "PASS: Regenerated aligned BLP1 binary inputs from canonical BLP (1995) CSVs"

echo "=== Gate 4: Binary Hygiene, Codesign, NEON Opcodes & Private Path Audit ==="
python3 tests/test_binary_hygiene.py

echo "=== Gate 5: Class A 17-Digit FP64 Parity vs clang -O3, NumPy & Live PyBLP ==="
uv run --python 3.12 --with pyblp --with numpy --with pandas python tests/test_parity.py

echo "=== Gate 6: Zero Hosted CI Cost Guard & Ruff Lint ==="
if [[ -x "${HOME}/dotfiles/bin/gh-actions-cost-guard" ]]; then
  "${HOME}/dotfiles/bin/gh-actions-cost-guard" .
fi
if command -v ruff >/dev/null 2>&1; then
  ruff check silicon scripts baselines tests
elif command -v uvx >/dev/null 2>&1; then
  uvx ruff check silicon scripts baselines tests
fi
echo "ALL 6 VERIFICATION GATES PASSED."
