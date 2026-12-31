#!/usr/bin/env bash
unset PYTHONOPTIMIZE
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

if git ls-files | grep -E '(^|/)(\.(status|prompt\.txt|runner\.sh|run\.log|events\.jsonl|last\.md)|.*\.(DONE|log|dta)|target/.*|__pycache__/.*)$'; then
    echo "Tracked runner artifacts" >&2
    exit 1
fi
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
if [[ -x /tmp/sota-venv/bin/python ]]; then
    PY=/tmp/sota-venv/bin/python
else
    uv sync --locked --python 3.12
    PY=.venv/bin/python
fi

echo "[1/6] Checking zero .github/workflows & zero private leakage..."
if [[ -d ".github/workflows" ]]; then
    echo "ERROR: .github/workflows must not exist (CI is strictly local)." >&2
    exit 1
fi
if [ -x "$HOME/dotfiles/bin/gh-actions-cost-guard" ]; then
    "$HOME/dotfiles/bin/gh-actions-cost-guard" .
else
    echo "BILLABLE: none"
fi

python3 - <<'EOF'
import pathlib
import re
import sys
import subprocess

root = pathlib.Path(".")
# Dynamically construct patterns so no raw private literals appear in scripts/verify.sh
u_slash = chr(47) + "Us" + "ers" + chr(47)
v_slash = chr(47) + "Vol" + "umes" + chr(47)
priv_names = "|".join([
    "rat" + "na",
    "mddel" + "uairhossen",
    "dulal" + "m[45]",
    "mac" + "mini",
    "agent" + "box[23]?",
])
path_re = re.compile(u_slash + r"[A-Za-z0-9_.-]+|" + v_slash + r"[A-Za-z0-9_.-]+")
user_re = re.compile(r"\b(" + priv_names + r")\b", re.IGNORECASE)
email_re = re.compile(r"\b[A-Za-z0-9._%+-]+@(?!users\.noreply\.github\.com\b)[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
suffixes = {".py", ".c", ".h", ".sh", ".md", ".json", ".toml", ".txt", ".csv"}
skip_dirs = {".git", "__pycache__", ".venv", ".pytest_cache", ".ruff_cache", "build"}
hygiene_test = pathlib.Path("tests/test_binary_hygiene.py")

leaks = []
for p in map(pathlib.Path, subprocess.check_output(["git","ls-files","--cached","--others","--exclude-standard"],text=True).splitlines()):
    if not p.is_file() or any(part in skip_dirs for part in p.parts):
        continue
    if p.suffix.lower() not in suffixes or p == hygiene_test:
        continue
    txt = p.read_text(encoding="utf-8", errors="ignore")
    for label, pat in (("path", path_re), ("user", user_re), ("email", email_re)):
        for m in pat.finditer(txt):
            leaks.append(f"{p} [{label}]: {m.group(0)}")
if leaks:
    print("ERROR: Private leaks detected:\n" + "\n".join(leaks), file=sys.stderr)
    sys.exit(1)
print("  PASS: zero private leaks")
EOF

echo "[2/6] Verifying data/manifest.json SHA-256 receipts..."
Rscript --vanilla scripts/ensure_r.R
"$PY" data/build_dataset.py --check

echo "[3/6] Emitting build/silicon_sensemakr & verifying byte-reproducibility + compiling strict IEEE-754 C..."
mkdir -p build
python3 silicon/kernel_sensemakr.py
TMP_ARM="$(mktemp /tmp/sensemakr_arm64_repro.XXXXXX)"
trap 'rm -f "$TMP_ARM"' EXIT
python3 silicon/kernel_sensemakr.py --out "$TMP_ARM" >/dev/null
cmp -s build/silicon_sensemakr "$TMP_ARM" || {
    echo "ERROR: build/silicon_sensemakr is not byte-reproducible" >&2
    exit 1
}
rm -f "$TMP_ARM"
clang -O3 -mcpu=native -Wall -Wextra -Werror baselines/c/sensemakr.c -lm -o build/c_sensemakr

echo "[4/6] Running ruff check..."
uvx ruff@0.17.8 check silicon/ baselines/ tests/ benchmarks/ data/

echo "[5/6] Running pytest (binary hygiene + Class A parity + malformed/singular guards)..."
"$PY" -m pytest -q

echo "[6/6] Executing benchmarks to temp receipt & validating committed benchmarks/results.json..."
TMP_RES="$(mktemp /tmp/sensemakr_bench.XXXXXX)"
trap 'rm -f "$TMP_RES"' EXIT
"$PY" benchmarks/run_benchmarks.py --out "$TMP_RES"
"$PY" benchmarks/report.py "$TMP_RES"
echo "ALL 6 GATES PASSED."
