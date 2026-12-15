import os
import re
import subprocess
import sys
import tempfile
import time
from typing import Any

TIMEOUT_SECONDS = 5


def _normalize_output(text: str) -> str:
    return text.replace("\r\n", "\n").strip()


def _detect_java_class_name(code: str) -> str:
    match = re.search(r"\bpublic\s+class\s+([A-Za-z_][A-Za-z0-9_]*)", code)
    if match:
        return match.group(1)
    return "Main"


def _build_compile_error_results(test_cases: list[dict[str, Any]], error_msg: str) -> dict[str, Any]:
    results = []
    for tc in test_cases:
        results.append(
            {
                "input": str(tc.get("input", "")),
                "expected": str(tc.get("expected", "")),
                "actual": "",
                "passed": False,
                "error": error_msg,
                "time_ms": 0.0,
            }
        )
    if not results:
        results.append(
            {
                "input": "",
                "expected": "",
                "actual": "",
                "passed": False,
                "error": error_msg,
                "time_ms": 0.0,
            }
        )
    return {"passed_all": False, "results": results}


def _execute_command(
    cmd: list[str], cwd: str, stdin_data: str, expected: str
) -> dict[str, Any]:
    start = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd,
            cwd=cwd,
            input=stdin_data,
            capture_output=True,
            text=True,
            timeout=TIMEOUT_SECONDS,
        )
        elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
        actual = _normalize_output(proc.stdout)
        expected_norm = _normalize_output(expected)
        stderr_norm = _normalize_output(proc.stderr)

        if proc.returncode != 0:
            err = stderr_norm or f"Process exited with code {proc.returncode}"
            return {
                "input": stdin_data,
                "expected": expected_norm,
                "actual": actual,
                "passed": False,
                "error": err,
                "time_ms": elapsed_ms,
            }

        passed = actual == expected_norm
        return {
            "input": stdin_data,
            "expected": expected_norm,
            "actual": actual,
            "passed": passed,
            "error": stderr_norm if (not passed and stderr_norm) else "",
            "time_ms": elapsed_ms,
        }
    except subprocess.TimeoutExpired:
        elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
        return {
            "input": stdin_data,
            "expected": _normalize_output(expected),
            "actual": "",
            "passed": False,
            "error": f"Time Limit Exceeded ({TIMEOUT_SECONDS}s timeout)",
            "time_ms": elapsed_ms,
        }
    except FileNotFoundError as exc:
        return {
            "input": stdin_data,
            "expected": _normalize_output(expected),
            "actual": "",
            "passed": False,
            "error": f"Runtime binary not found: {exc.filename or cmd[0]}",
            "time_ms": 0.0,
        }


def run_code(language: str, code: str, test_cases: list[dict]) -> dict:
    """Run Python, Java, or C code against test_cases inside an isolated temp directory."""
    lang = (language or "").strip().lower()
    if lang not in {"python", "java", "c"}:
        return _build_compile_error_results(
            test_cases, f"Unsupported language: {language}. Choose python, java, or c."
        )

    if not code or not code.strip():
        return _build_compile_error_results(test_cases, "No code provided.")

    cases = test_cases if test_cases else [{"input": "", "expected": ""}]

    with tempfile.TemporaryDirectory() as tmpdir:
        run_cmd: list[str]

        if lang == "python":
            src_path = os.path.join(tmpdir, "main.py")
            with open(src_path, "w", encoding="utf-8") as f:
                f.write(code)
            run_cmd = [sys.executable, src_path]

        elif lang == "java":
            class_name = _detect_java_class_name(code)
            src_path = os.path.join(tmpdir, f"{class_name}.java")
            with open(src_path, "w", encoding="utf-8") as f:
                f.write(code)
            try:
                compile_proc = subprocess.run(
                    ["javac", src_path],
                    cwd=tmpdir,
                    capture_output=True,
                    text=True,
                    timeout=TIMEOUT_SECONDS,
                )
            except subprocess.TimeoutExpired:
                return _build_compile_error_results(
                    cases, f"Java compilation timed out ({TIMEOUT_SECONDS}s limit)."
                )
            except FileNotFoundError:
                return _build_compile_error_results(
                    cases, "Java compiler (javac) not found in PATH."
                )

            if compile_proc.returncode != 0:
                err = _normalize_output(compile_proc.stderr or compile_proc.stdout)
                return _build_compile_error_results(cases, f"Compilation Error:\n{err}")

            run_cmd = ["java", "-cp", tmpdir, class_name]

        else:  # lang == "c"
            src_path = os.path.join(tmpdir, "main.c")
            exe_path = os.path.join(tmpdir, "main.exe")
            with open(src_path, "w", encoding="utf-8") as f:
                f.write(code)
            try:
                compile_proc = subprocess.run(
                    ["gcc", src_path, "-o", exe_path],
                    cwd=tmpdir,
                    capture_output=True,
                    text=True,
                    timeout=TIMEOUT_SECONDS,
                )
            except subprocess.TimeoutExpired:
                return _build_compile_error_results(
                    cases, f"C compilation timed out ({TIMEOUT_SECONDS}s limit)."
                )
            except FileNotFoundError:
                return _build_compile_error_results(
                    cases, "C compiler (gcc) not found in PATH."
                )

            if compile_proc.returncode != 0:
                err = _normalize_output(compile_proc.stderr or compile_proc.stdout)
                return _build_compile_error_results(cases, f"Compilation Error:\n{err}")

            run_cmd = [exe_path]

        results = []
        for tc in cases:
            tc_input = str(tc.get("input", ""))
            tc_expected = str(tc.get("expected", ""))
            results.append(_execute_command(run_cmd, tmpdir, tc_input, tc_expected))

        passed_all = bool(results) and all(r["passed"] for r in results)
        return {"passed_all": passed_all, "results": results}
