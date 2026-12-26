#!/usr/bin/env python3
"""
Web server for the Decision Tree Churn Prediction project.

Serves the HTML/CSS interface (./web) and runs the decision tree model written
in Python, Java or C++ as a real subprocess (compiling first when needed).
Uses only the Python standard library - no Flask or pip install required.

    python3 server.py            # then open http://localhost:8000
    python3 server.py 9000       # custom port

Environment variables JAVA_HOME (or JAVAC/JAVA) can point to a JDK that is not
on PATH. A user-local JDK at ~/.local/share/data-mining-project/jdk is also
detected automatically.
"""
import csv
import json
import os
import shutil
import subprocess
import sys
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.dirname(os.path.abspath(__file__))
WEB = os.path.join(ROOT, "web")
BUILD = os.path.join(ROOT, "build")
DATA = os.path.join(ROOT, "dataset", "online_shopping_churn_70.csv")
PY_SRC = os.path.join(ROOT, "models", "python", "decision_tree.py")
JAVA_SRC = os.path.join(ROOT, "models", "java", "DecisionTree.java")
CPP_SRC = os.path.join(ROOT, "models", "cpp", "decision_tree.cpp")
CPP_BIN = os.path.join(BUILD, "decision_tree_cpp" + (".exe" if os.name == "nt" else ""))
JAVA_OUT = os.path.join(BUILD, "java")
LOCAL_JDK = os.path.expanduser("~/.local/share/data-mining-project/jdk")


def find_tool(name, env_var):
    if os.environ.get(env_var):
        return os.environ[env_var]
    if os.environ.get("JAVA_HOME") and name in ("java", "javac"):
        p = os.path.join(os.environ["JAVA_HOME"], "bin", name)
        if os.path.exists(p) or os.path.exists(p + ".exe"):
            return p
    if name in ("java", "javac"):
        p = os.path.join(LOCAL_JDK, "bin", name)
        if os.path.exists(p) or os.path.exists(p + ".exe"):
            return p
    return shutil.which(name)


def toolchain():
    python_candidates = [
        sys.executable,
        os.path.join(ROOT, ".venv", "bin", "python"),
        os.path.join(ROOT, ".venv", "Scripts", "python.exe"),
    ]
    python_model = sys.executable
    for candidate in dict.fromkeys(p for p in python_candidates if os.path.isfile(p)):
        check = subprocess.run(
            [candidate, "-c", "import sklearn"],
            capture_output=True, text=True, timeout=10)
        if check.returncode == 0:
            python_model = candidate
            break
    return {
        "python": {"run": python_model},
        "java": {"compile": find_tool("javac", "JAVAC"), "run": find_tool("java", "JAVA")},
        "cpp": {"compile": find_tool("g++", "CXX") or shutil.which("clang++")},
    }


def version_of(cmd):
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
        return (out.stdout or out.stderr).strip().splitlines()[0]
    except Exception:
        return None


def languages():
    tc = toolchain()
    python_check = subprocess.run(
        [tc["python"]["run"], "-c", "import sklearn"],
        capture_output=True, text=True, timeout=10)
    python_available = python_check.returncode == 0
    return {
        "python": {"name": "Python", "available": python_available,
                   "version": version_of([tc["python"]["run"], "--version"]),
                   "source": os.path.relpath(PY_SRC, ROOT),
                   "hint": "" if python_available else "Install model dependencies: pip install -r requirements.txt"},
        "java": {"name": "Java", "available": bool(tc["java"]["compile"] and tc["java"]["run"]),
                 "version": version_of([tc["java"]["compile"], "-version"]) if tc["java"]["compile"] else None,
                 "source": os.path.relpath(JAVA_SRC, ROOT),
                 "hint": "Install a JDK: sudo apt install default-jdk (or set JAVA_HOME)"},
        "cpp": {"name": "C++", "available": bool(tc["cpp"]["compile"]),
                "version": version_of([tc["cpp"]["compile"], "--version"]) if tc["cpp"]["compile"] else None,
                "source": os.path.relpath(CPP_SRC, ROOT),
                "hint": "Install a C++ compiler, such as g++ or clang++."},
    }


def needs_build(src, out):
    return not os.path.exists(out) or os.path.getmtime(out) < os.path.getmtime(src)


def compile_step(lang, tc):
    """Returns (command list or None, log dict or None)."""
    os.makedirs(BUILD, exist_ok=True)
    if lang == "cpp" and needs_build(CPP_SRC, CPP_BIN):
        cmd = [tc["cpp"]["compile"], "-O2", "-std=c++17", "-o", CPP_BIN, CPP_SRC]
    elif lang == "java" and needs_build(JAVA_SRC, os.path.join(JAVA_OUT, "DecisionTree.class")):
        cmd = [tc["java"]["compile"], "-d", JAVA_OUT, JAVA_SRC]
    else:
        return {"skipped": True, "message": "Using cached build (source unchanged)"} if lang != "python" else None
    t = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    return {"skipped": False, "command": display_cmd(cmd), "ok": proc.returncode == 0,
            "output": proc.stdout + proc.stderr, "ms": (time.perf_counter() - t) * 1000}


def display_cmd(cmd):
    out = []
    for c in cmd:
        c = os.path.relpath(c, ROOT) if os.path.isabs(c) and c.startswith(ROOT) else c
        out.append(f'"{c}"' if (" " in c or "," in c) else c)
    return " ".join(out)


def run_model(lang, params):
    langs = languages()
    if lang not in langs:
        return 400, {"error": f"Unknown language '{lang}'"}
    if not langs[lang]["available"]:
        return 200, {"ok": False, "error": f"{langs[lang]['name']} toolchain not found. {langs[lang].get('hint', '')}"}
    tc = toolchain()
    args = ["--data", DATA,
            "--max-depth", str(int(params.get("max_depth", 4))),
            "--min-samples", str(int(params.get("min_samples", 2))),
            "--test-ratio", str(float(params.get("test_ratio", 0.2))),
            "--seed", str(int(params.get("seed", 42)))]
    if params.get("predict"):
        args += ["--predict", str(params["predict"])]

    comp = compile_step(lang, tc)
    if comp and not comp.get("skipped") and not comp["ok"]:
        return 200, {"ok": False, "error": "Compilation failed", "compile": comp}

    if lang == "python":
        cmd = [tc["python"]["run"], PY_SRC] + args
    elif lang == "java":
        cmd = [tc["java"]["run"], "-cp", JAVA_OUT, "DecisionTree"] + args
    elif lang == "cpp":
        cmd = [CPP_BIN] + args
    else:
        return 400, {"error": f"Unknown language '{lang}'"}
    t = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60, cwd=ROOT)
    wall = (time.perf_counter() - t) * 1000
    resp = {"ok": proc.returncode == 0, "command": display_cmd(cmd), "compile": comp,
            "wall_ms": wall, "stdout": proc.stdout, "stderr": proc.stderr}
    if proc.returncode == 0:
        try:
            resp["result"] = json.loads(proc.stdout)
        except json.JSONDecodeError as e:
            resp.update(ok=False, error=f"Invalid JSON output: {e}")
    else:
        resp["error"] = f"Process exited with code {proc.returncode}"
    return 200, resp


def dataset():
    with open(DATA, newline="", encoding="utf-8") as f:
        rows = [[c.strip() for c in r] for r in csv.reader(f) if any(c.strip() for c in r)]
    return {"columns": rows[0], "rows": rows[1:]}


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *a, **kw):
        super().__init__(*a, directory=WEB, **kw)

    def send_json(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/api/languages":
            return self.send_json(200, languages())
        if self.path == "/api/dataset":
            return self.send_json(200, dataset())
        if self.path.startswith("/api/source/"):
            lang = self.path.rsplit("/", 1)[-1]
            src = {"python": PY_SRC, "java": JAVA_SRC, "cpp": CPP_SRC}.get(lang)
            if not src:
                return self.send_json(404, {"error": "not found"})
            with open(src, encoding="utf-8") as f:
                return self.send_json(200, {"source": f.read(), "path": os.path.relpath(src, ROOT)})
        return super().do_GET()

    def do_POST(self):
        if self.path != "/api/run":
            return self.send_json(404, {"error": "not found"})
        try:
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length) or b"{}")
            code, resp = run_model(body.get("language", "python"), body)
        except subprocess.TimeoutExpired:
            code, resp = 200, {"ok": False, "error": "Execution timed out"}
        except Exception as e:  # report any failure to the UI
            code, resp = 500, {"ok": False, "error": str(e)}
        self.send_json(code, resp)

    def log_message(self, fmt, *args):
        sys.stderr.write("[server] " + (fmt % args) + "\n")


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
    print(f"Decision Tree Churn Predictor running at http://localhost:{port}")
    for k, v in languages().items():
        print(f"  {v['name']:7s} {'OK  ' if v['available'] else 'MISSING'} {v['version'] or v.get('hint', '')}")
    ThreadingHTTPServer(("0.0.0.0", port), Handler).serve_forever()
