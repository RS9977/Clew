"""LLVM-IR side of the Clew program encoder.

emit_ir, function_sizes   emit -O0 LLVM IR for a translation unit and approximately count instructions per function
split_functions           split an IR module into its function bodies
run_compiler              run a compiler command in its own process group with resource limits and a timeout
We used clang from LLVM 22.1.8; set CLEW_CLANG or pass --clang to scripts/predict.py.  Work directories are private
temporary directories under the system temporary directory, or under $CLEW_SCRATCH if it is set.
"""
from __future__ import annotations

import os
import re
import resource
import signal
import subprocess
import tempfile
from pathlib import Path

CLANG = os.environ.get("CLEW_CLANG", "clang")
MAX_OUTPUT_BYTES = 512 * 1024 * 1024
MAX_ADDRESS_SPACE = 16 * 1024 * 1024 * 1024


def scratch_dir(prefix: str = "clew") -> Path:
    """A new private work directory; the caller removes it."""
    parent = os.environ.get("CLEW_SCRATCH") or None   # None: the system temporary directory
    if parent:
        os.makedirs(parent, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=prefix + "_", dir=parent)).resolve()


def _limit_resources(pid: int) -> None:
    """Limit the file size and address space of a running compiler, keeping hard limits that are already lower.  Set
    from the parent, so that no Python code runs between fork and exec; Linux only (skipped elsewhere)."""
    if not hasattr(resource, "prlimit"):
        return
    for kind, limit in ((resource.RLIMIT_FSIZE, MAX_OUTPUT_BYTES), (resource.RLIMIT_AS, MAX_ADDRESS_SPACE)):
        hard = resource.prlimit(pid, kind)[1]
        if hard != resource.RLIM_INFINITY:
            limit = min(limit, hard)
        resource.prlimit(pid, kind, (limit, limit))


def run_compiler(argv: list[str], workdir: Path, cwd: Path | str | None = None, timeout: int = 120):
    """Run a compiler with workdir as its temporary directory.  On a timeout, kill its whole process group (clang can
    run the actual compilation in a child process) and raise subprocess.TimeoutExpired."""
    with subprocess.Popen(argv, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                          env={**os.environ, "TMPDIR": str(workdir)}, start_new_session=True) as proc:
        try:
            _limit_resources(proc.pid)
            out, err = proc.communicate(timeout=timeout)
        except BaseException:
            try:
                os.killpg(proc.pid, signal.SIGKILL)   # start_new_session: the group id is the child's pid
            except ProcessLookupError:
                pass                                  # every process of the group has already exited
            raise
    return subprocess.CompletedProcess(argv, proc.returncode, out, err)


def emit_ir(tu: dict, out: Path, level: str = "-O0", timeout: int = 180) -> bool:
    """clang -S -emit-llvm for one translation unit of a program, honouring its include/define flags.
    Returns False, after printing the start of clang's error output, if no IR was written."""
    r = run_compiler(
        [CLANG, level, "-w", "-S", "-emit-llvm", tu["src"], "-o", str(out), *tu["extra"]],
        workdir=out.parent, cwd=tu.get("cwd") or None, timeout=timeout,
    )
    ok = r.returncode == 0 and out.exists()
    if not ok:
        print(f"[clew] {CLANG} exited with status {r.returncode}: {r.stderr.strip()[:2000]}", flush=True)
    return ok


def function_sizes(ll: Path) -> dict[str, float]:
    """Approximate IR instruction count per function, for filtering and ranking functions: the number of text lines in
    its body that are not blank, comments or labels.  An instruction printed on several lines (such as a switch)
    counts once per line, and functions with quoted names are not counted."""
    sizes: dict[str, float] = {}
    name, cur = None, 0
    for line in ll.read_text(errors="replace").splitlines():
        st = line.strip()
        if st.startswith("define "):
            m = re.search(r"@([\w.$]+)\s*\(", st)
            name, cur = (m.group(1) if m else None), 0
        elif st == "}" and name:
            sizes[name] = float(cur)
            name = None
        elif name and st and not st.startswith(";") and not re.match(r"^[\w.]+:", st):
            cur += 1
    return sizes


def split_functions(ll_path: Path) -> dict[str, str]:
    """Split a .ll file's text into {function_name: full_ir_text_of_that_function}.

    Scan for lines starting with 'define ' (capture the function name from '@name('),
    text runs from that line through the matching '}' at column 0 (inclusive).
    Mirror the line-scanning style of function_sizes but capture full text,
    not just counts.
    """
    text = ll_path.read_text(errors="replace")
    lines = text.splitlines(keepends=False)

    functions: dict[str, str] = {}
    cur_func_name: str | None = None
    cur_lines: list[str] = []

    for line in lines:
        st = line.strip()

        # Start of a new function
        if st.startswith("define "):
            # If we were in a function, we've exited it (no closing } yet), so skip
            if cur_func_name is not None:
                cur_func_name = None
                cur_lines = []

            # Extract function name from '@name('
            m = re.search(r"@([\w.$]+)\s*\(", st)
            if m:
                cur_func_name = m.group(1)
                cur_lines = [line]
            continue

        # If we're inside a function
        if cur_func_name is not None:
            cur_lines.append(line)

            # Check for closing brace at column 0 (end of function)
            if st == "}":
                functions[cur_func_name] = "\n".join(cur_lines)
                cur_func_name = None
                cur_lines = []

    return functions


