"""Binary hygiene, full-disassembly reg-31 safety, NEON verification, codesign, and zero-leak tests."""

from __future__ import annotations

import hashlib
import json
import pathlib
import re
import subprocess
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
BINARY = ROOT / "build" / "silicon_sensemakr"
MANIFEST_PATH = ROOT / "data" / "manifest.json"
MAX_BINARY_BYTES = 65_536
ALLOWED_DYLIBS = {"/usr/lib/libSystem.B.dylib"}

PRIVATE_PATH_RE = re.compile(r"/Users/[A-Za-z0-9_.-]+|/Volumes/[A-Za-z0-9_.-]+")
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@(?!users\.noreply\.github\.com\b)[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PRIVATE_USER_RE = re.compile(r"\b(ratna|mddeluairhossen|dulalm[45]|macmini|agentbox[23]?)\b", re.IGNORECASE)
TEXT_SUFFIXES = {".py", ".c", ".h", ".sh", ".md", ".json", ".toml", ".txt", ".csv"}

FORBIDDEN_REG31_PATTERNS = [
    re.compile(r"\b(add|sub|adds|subs|orr|and|eor)\s+x\d+,\s*x\d+,\s*xzr\b"),
    re.compile(r"\bmov\s+x\d+,\s*xzr\b"),
    re.compile(r"\b(add|adds|orr|and|eor)\s+x\d+,\s*xzr,\s*x\d+\b"),
]


def test_binary_exists_and_size_budget() -> None:
    assert BINARY.is_file(), f"Missing ARM64 binary: {BINARY}"
    size = BINARY.stat().st_size
    assert 4096 <= size <= MAX_BINARY_BYTES, f"Binary size {size} exceeds {MAX_BINARY_BYTES} B budget"


def test_binary_byte_reproducible() -> None:
    assert BINARY.is_file(), f"Missing ARM64 binary: {BINARY}"
    with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as tf:
        tmp_path = pathlib.Path(tf.name)
    try:
        subprocess.run(
            ["python3", str(ROOT / "silicon" / "kernel_sensemakr.py"), "--out", str(tmp_path)],
            check=True,
            capture_output=True,
            text=True,
        )
        assert tmp_path.read_bytes() == BINARY.read_bytes(), "Re-emitted binary differs byte-for-byte"
    finally:
        tmp_path.unlink(missing_ok=True)


def test_zero_external_symbols_nm_u() -> None:
    proc = subprocess.run(["nm", "-u", str(BINARY)], capture_output=True, text=True, check=False)
    assert proc.stdout.strip() == "", f"Unexpected undefined external symbols:\n{proc.stdout}"


def test_otool_l_minimal_linkage() -> None:
    proc = subprocess.run(["otool", "-L", str(BINARY)], capture_output=True, text=True, check=True)
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    assert len(lines) >= 1, f"Unexpected otool -L output: {proc.stdout!r}"
    deps = [ln.split(" (", 1)[0] for ln in lines[1:]]
    assert deps == [] or set(deps) <= ALLOWED_DYLIBS, f"Unexpected dylibs: {deps}"


def test_valid_codesign() -> None:
    proc = subprocess.run(["codesign", "-vvv", str(BINARY)], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"codesign -vvv failed:\n{proc.stdout}\n{proc.stderr}"


def test_neon_opcodes_and_full_disassembly_reg31_hygiene() -> None:
    dis = subprocess.check_output(["otool", "-tvj", str(BINARY)], text=True)
    lines = dis.splitlines()

    neon_2d = [ln for ln in lines if ".2d" in ln]
    neon_fma = [ln for ln in lines if re.search(r"\b(fmla|fmls)\.2d\b", ln)]
    movi_2d = [ln for ln in lines if re.search(r"\bmovi\.2d\b", ln)]
    eor_16b = [ln for ln in lines if re.search(r"\beor\b.*\.16b\b", ln)]
    svc_lines = [ln for ln in lines if "svc\t#0x80" in ln or "svc #0x80" in ln]
    cntvct_lines = [ln for ln in lines if "CNTVCT_EL0" in ln or "cntvct_el0" in ln]

    assert len(neon_2d) >= 30, f"Expected >= 30 128-bit NEON .2d opcodes, found {len(neon_2d)}"
    assert len(neon_fma) >= 4, f"Expected >= 4 NEON fmla/fmls.2d opcodes, found {len(neon_fma)}"
    assert len(movi_2d) >= 4, f"Expected >= 4 movi.2d zeroing opcodes, found {len(movi_2d)}"
    assert not eor_16b, "Forbidden eor.16b zeroing found:\n" + "\n".join(eor_16b)
    assert len(svc_lines) >= 4, f"Expected direct XNU svc #0x80 syscalls, found {len(svc_lines)}"
    assert len(cntvct_lines) >= 2, f"Expected CNTVCT_EL0 timing reads, found {len(cntvct_lines)}"

    insn_lines = [ln for ln in lines if re.match(r"^[0-9a-f]{16}\t", ln)]
    assert len(insn_lines) >= 800, f"Unexpectedly short disassembly: {len(insn_lines)} instructions"

    bad_reg31 = []
    for ln in insn_lines:
        for pat in FORBIDDEN_REG31_PATTERNS:
            if pat.search(ln):
                bad_reg31.append(ln)
                break
    assert not bad_reg31, "Detected forbidden register-31 (SP/XZR) bug in disassembly:\n" + "\n".join(
        bad_reg31
    )


def test_zero_private_leaks_and_no_github_workflows() -> None:
    assert not (ROOT / ".github" / "workflows").exists(), ".github/workflows must not exist (CI is local)"
    leaks = []
    self_rel = pathlib.Path("tests/test_binary_hygiene.py")
    files = subprocess.check_output(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard"], text=True, cwd=ROOT
    )
    for p in (ROOT / f for f in files.splitlines()):
        if not p.is_file():
            continue
        rel = p.relative_to(ROOT)
        if any(part in {".git", "__pycache__", ".venv", ".pytest_cache", ".ruff_cache"} for part in rel.parts):
            continue
        if p.suffix.lower() not in TEXT_SUFFIXES:
            continue
        if rel == self_rel:
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore")
        for label, pat in (
            ("private-path", PRIVATE_PATH_RE),
            ("email", EMAIL_RE),
            ("private-user", PRIVATE_USER_RE),
        ):
            for m in pat.finditer(txt):
                leaks.append(f"{rel} [{label}]: {m.group(0)}")
    assert not leaks, "Found private leaks:\n" + "\n".join(leaks)


def test_manifest_sha256_receipts_match() -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    files = manifest.get("files", [])
    assert files, "Manifest contains no files"
    for entry in files:
        rel_path = entry["file"]
        target = ROOT / rel_path
        assert target.is_file(), f"Missing fixture: {target}"
        actual_size = target.stat().st_size
        assert actual_size == entry["size_bytes"], (
            f"Size mismatch for {rel_path}: {actual_size} != {entry['size_bytes']}"
        )
        digest = hashlib.sha256(target.read_bytes()).hexdigest()
        assert digest == entry["sha256"], f"SHA-256 mismatch for {rel_path}"
