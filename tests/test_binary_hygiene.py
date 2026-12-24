"""Gate 4: Raw ARM64+NEON binary hygiene, Mach-O signature, NEON opcode, and path-leak audit."""

from __future__ import annotations

import pathlib
import re
import subprocess

ROOT = pathlib.Path(__file__).resolve().parent.parent
BINARY = ROOT / "dist" / "blp_arm64"

PRIVATE_PATH_RE = re.compile(r"/Users/[A-Za-z0-9_.-]+|/Volumes/[A-Za-z0-9_.-]+")
TEXT_SUFFIXES = {".py", ".c", ".h", ".sh", ".md", ".json", ".txt", ".toml", ".yml", ".yaml"}


def test_binary_size_under_64k() -> None:
    assert BINARY.exists(), f"Missing binary: {BINARY}"
    size = BINARY.stat().st_size
    assert 4096 <= size <= 65536, f"Binary size {size} B outside [4096, 65536]"


def test_zero_undefined_symbols() -> None:
    proc = subprocess.run(["nm", "-u", str(BINARY)], check=False, capture_output=True, text=True)
    # `nm -u` on a pure-syscall Mach-O prints empty stdout (no libc/libm imports)
    assert proc.stdout.strip() == "", f"Unexpected undefined symbols:\n{proc.stdout}"


def test_codesign_valid() -> None:
    proc = subprocess.run(["codesign", "-vvv", str(BINARY)], check=False, capture_output=True, text=True)
    assert proc.returncode == 0, f"codesign failed:\n{proc.stderr}"


def test_neon_opcodes_and_full_reg31_audit() -> None:
    proc = subprocess.run(["otool", "-tvj", str(BINARY)], check=True, capture_output=True, text=True)
    lines = [ln for ln in proc.stdout.splitlines() if "\t" in ln]
    disasm = proc.stdout

    # Verify genuine 128-bit NEON FP64 instructions are emitted (NaN-propagating fmax/fmin + fcmgt)
    required_opcodes = [
        "fmla.2d",
        "fmul.2d",
        "fadd.2d",
        "fsub.2d",
        "fdiv.2d",
        "fmls.2d",
        "frintn.2d",
        "fcvtns.2d",
        "shl.2d",
        "fmax.2d",
        "fmin.2d",
        "fcmgt.2d",
        "bic.16b",
    ]
    for op in required_opcodes:
        assert op in disasm, f"Missing required 128-bit NEON opcode: {op}"

    # Verify direct XNU syscalls and hardware timer
    assert "svc\t#0x80" in disasm, "Missing direct XNU syscall svc #0x80"
    assert "CNTVCT_EL0" in disasm and "CNTFRQ_EL0" in disasm, "Missing ARM64 monotonic counter reads"

    # FULL DISASSEMBLY REG-31 AUDIT (every instruction, not just prologue):
    # 1. Misencoded `ORR Xd, XZR, X31` disassembles as `mov xN, xzr` (zeroes register instead of copying SP!)
    bad_mov_xzr = [ln for ln in lines if re.search(r"\bmov\s+x\d+,\s*xzr\b", ln)]
    assert bad_mov_xzr == [], "Misencoded reg-31 `mov x*, xzr` found:\n" + "\n".join(bad_mov_xzr)

    # 2. Every `mov xN, sp` anywhere in the binary must be a valid `ADD Xd, SP, #0` (0x910003e0 | rd),
    #    and none may appear in the entry prologue (first 32 instructions).
    for idx, ln in enumerate(lines):
        m = re.search(r"\t([0-9a-f]{8})\tmov\s+x(\d+),\s*sp\b", ln)
        if m:
            word = int(m.group(1), 16)
            rd = int(m.group(2))
            assert word == (0x910003E0 | rd), f"Unexpected encoding for mov x{rd}, sp: {ln}"
            assert idx >= 32, f"Unexpected `mov x{rd}, sp` in entry prologue (instr {idx}): {ln}"


def test_zero_private_path_leaks_and_zero_workflows() -> None:
    wf_dir = ROOT / ".github" / "workflows"
    assert not wf_dir.exists() or list(wf_dir.iterdir()) == [], "Hosted GitHub workflows are forbidden"

    leaks: list[str] = []
    for path in ROOT.rglob("*"):
        if ".git" in path.parts or "__pycache__" in path.parts:
            continue
        if path.is_file() and path.suffix in TEXT_SUFFIXES:
            content = path.read_text(encoding="utf-8", errors="ignore")
            for lineno, line in enumerate(content.splitlines(), start=1):
                if path.resolve() == pathlib.Path(__file__).resolve() and "PRIVATE_PATH_RE" in line:
                    continue
                if PRIVATE_PATH_RE.search(line):
                    leaks.append(f"{path.relative_to(ROOT)}:{lineno}: {line.strip()[:120]}")
    assert leaks == [], "Private host path leak(s) detected:\n" + "\n".join(leaks)


if __name__ == "__main__":
    test_binary_size_under_64k()
    test_zero_undefined_symbols()
    test_codesign_valid()
    test_neon_opcodes_and_full_reg31_audit()
    test_zero_private_path_leaks_and_zero_workflows()
    print("PASS: test_binary_hygiene (all 5 checks, full disassembly reg-31 audit)")
