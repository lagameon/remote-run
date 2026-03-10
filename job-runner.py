#!/usr/bin/env python3
"""
Job Runner — lightweight job queue for remote compute servers.
Zero dependencies (stdlib only).

Usage:
    python3 job-runner.py                        # default port 9810
    PORT=9810 python3 job-runner.py              # explicit

Endpoints:
    GET  /health            — health check
    GET  /jobs              — list jobs (?status=running&limit=50)
    POST /jobs              — submit job (JSON body, see below)
    GET  /jobs/<id>         — job detail
    GET  /jobs/<id>/log     — job log (?tail=200 or ?offset=0&limit=100)
    POST /jobs/<id>/cancel  — cancel job
    POST /jobs/cleanup      — delete old logs (?days=7)
    GET  /gpu               — GPU status

Submit body:
    {
      "name": "train-v2",
      "script_path": "/home/user/scripts/train.py",
      "args": ["--phase", "1"],          # optional
      "env": {"CUDA_VISIBLE_DEVICES": "0"},  # optional
      "cwd": "/home/user/project",      # optional (default: script dir)
      "gpu": true,                       # optional (default: true)
      "python_path": "python3",          # optional
      "timeout": 3600,                   # optional (0=no limit, default: 0)
      "max_retries": 0,                  # optional
      "callback_url": "http://..."       # optional, POST result on completion
    }

Progress protocol:
    Scripts can print [progress X/Y] or [progress X%] to stdout for ETA.
    For multiprocessing scripts using Pool.map(), the main process blocks until
    all workers finish — no progress output during that time. Use
    pool.imap_unordered() instead to iterate results as they complete:

        with Pool(N) as pool:
            for i, result in enumerate(pool.imap_unordered(fn, items)):
                print(f"[progress {i+1}/{len(items)}]")
                # process result...

Auth:
    Set AUTH_TOKEN env var to require Authorization: Bearer <token> header.

Environment variables:
    PORT            — HTTP port (default: 9810)
    AUTH_TOKEN      — Bearer token for API auth (default: none)
    DATA_DIR        — Data directory for DB + logs (default: ~/remote-run)
    MAX_CPU_WORKERS — Parallel CPU job slots (default: cores/4)
"""

from __future__ import annotations

import json
import os
import queue
import re
import signal
import sqlite3
import subprocess
import threading
import time
import uuid
from http.server import HTTPServer, BaseHTTPRequestHandler
from pathlib import Path
from urllib.request import Request, urlopen

PORT = int(os.environ.get("PORT", "9810"))
AUTH_TOKEN = os.environ.get("AUTH_TOKEN", "")
DATA_DIR = Path(os.environ.get("DATA_DIR", str(Path.home() / "remote-run")))
SCRIPTS_DIR = DATA_DIR / "scripts"
LOGS_DIR = DATA_DIR / "logs"
DB_PATH = DATA_DIR / "jobs.db"
_default_cpu_workers = max(4, (os.cpu_count() or 8) // 4)
MAX_CPU_WORKERS = int(os.environ.get("MAX_CPU_WORKERS", str(_default_cpu_workers)))


# ── Database ──────────────────────────────────────────────────


def init_db() -> sqlite3.Connection:
    """Initialize SQLite database with WAL mode."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    SCRIPTS_DIR.mkdir(exist_ok=True)
    LOGS_DIR.mkdir(exist_ok=True)

    conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA busy_timeout=5000")
    conn.execute("""
        CREATE TABLE IF NOT EXISTS jobs (
            id          TEXT PRIMARY KEY,
            name        TEXT NOT NULL,
            script_path TEXT NOT NULL,
            status      TEXT NOT NULL DEFAULT 'queued',
            gpu         INTEGER DEFAULT 1,
            python_path TEXT DEFAULT 'python3',
            args        TEXT DEFAULT '[]',
            env         TEXT DEFAULT '{}',
            cwd         TEXT DEFAULT '',
            timeout     INTEGER DEFAULT 0,
            max_retries INTEGER DEFAULT 0,
            retry_count INTEGER DEFAULT 0,
            callback_url TEXT DEFAULT '',
            created_at  TEXT NOT NULL,
            started_at  TEXT,
            finished_at TEXT,
            exit_code   INTEGER,
            error       TEXT
        )
    """)
    # Migrate: add new columns if missing
    cols = {r[1] for r in conn.execute("PRAGMA table_info(jobs)").fetchall()}
    migrations = {
        "args": "TEXT DEFAULT '[]'",
        "env": "TEXT DEFAULT '{}'",
        "cwd": "TEXT DEFAULT ''",
        "timeout": "INTEGER DEFAULT 0",
        "max_retries": "INTEGER DEFAULT 0",
        "retry_count": "INTEGER DEFAULT 0",
        "callback_url": "TEXT DEFAULT ''",
    }
    for col, typedef in migrations.items():
        if col not in cols:
            conn.execute(f"ALTER TABLE jobs ADD COLUMN {col} {typedef}")
    conn.commit()
    return conn


_db_lock = threading.Lock()


def db_execute(conn: sqlite3.Connection, sql: str, params: tuple = ()) -> list[dict]:
    with _db_lock:
        conn.row_factory = sqlite3.Row
        cur = conn.execute(sql, params)
        rows = [dict(r) for r in cur.fetchall()]
        conn.commit()
        return rows


def db_insert(conn: sqlite3.Connection, sql: str, params: tuple = ()) -> None:
    with _db_lock:
        conn.execute(sql, params)
        conn.commit()


# ── Job Runner ────────────────────────────────────────────────


class JobRunner:
    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn
        self._gpu_queue: queue.Queue[str] = queue.Queue()
        self._cpu_queue: queue.Queue[str] = queue.Queue()
        self._current_gpu_id: str | None = None
        self._current_gpu_proc: subprocess.Popen | None = None
        self._current_cpu: dict[str, subprocess.Popen] = {}  # id -> proc
        self._lock = threading.Lock()

        # GPU worker (serial)
        self._gpu_thread = threading.Thread(target=self._worker, args=(self._gpu_queue, True), daemon=True)
        self._gpu_thread.start()

        # CPU workers (parallel)
        for i in range(MAX_CPU_WORKERS):
            t = threading.Thread(target=self._worker, args=(self._cpu_queue, False), daemon=True)
            t.start()

        # Mark stale running jobs as failed (lost on restart)
        stale = db_execute(conn, "SELECT id FROM jobs WHERE status = 'running'")
        if stale:
            now = _now()
            for row in stale:
                db_insert(conn,
                    "UPDATE jobs SET status = 'failed', finished_at = ?, exit_code = -15, "
                    "error = 'Process lost on runner restart' WHERE id = ?",
                    (now, row["id"]))
            print(f"[job-runner] Cleaned {len(stale)} stale running jobs from previous session")

        # Re-queue stuck jobs
        stuck = db_execute(conn, "SELECT id, gpu FROM jobs WHERE status = 'queued' ORDER BY created_at")
        for row in stuck:
            if row["gpu"]:
                self._gpu_queue.put(row["id"])
            else:
                self._cpu_queue.put(row["id"])

    def submit(self, job_id: str, gpu: bool) -> None:
        if gpu:
            self._gpu_queue.put(job_id)
        else:
            self._cpu_queue.put(job_id)

    def cancel(self, job_id: str) -> bool:
        with self._lock:
            if self._current_gpu_id == job_id and self._current_gpu_proc:
                self._current_gpu_proc.send_signal(signal.SIGTERM)
                return True
            if job_id in self._current_cpu:
                self._current_cpu[job_id].send_signal(signal.SIGTERM)
                return True
        rows = db_execute(self.conn, "SELECT status FROM jobs WHERE id = ?", (job_id,))
        if rows and rows[0]["status"] == "queued":
            db_insert(self.conn,
                "UPDATE jobs SET status = 'cancelled', finished_at = ? WHERE id = ?",
                (_now(), job_id))
            return True
        return False

    @property
    def current_job_id(self) -> str | None:
        return self._current_gpu_id

    @property
    def running_jobs(self) -> list[str]:
        with self._lock:
            ids = list(self._current_cpu.keys())
            if self._current_gpu_id:
                ids.append(self._current_gpu_id)
            return ids

    @property
    def queue_depth(self) -> int:
        return self._gpu_queue.qsize() + self._cpu_queue.qsize()

    def _worker(self, q: queue.Queue, is_gpu: bool):
        while True:
            job_id = q.get()
            rows = db_execute(self.conn, "SELECT * FROM jobs WHERE id = ?", (job_id,))
            if not rows or rows[0]["status"] != "queued":
                continue

            job = rows[0]
            log_path = LOGS_DIR / f"{job_id}.log"

            db_insert(self.conn,
                "UPDATE jobs SET status = 'running', started_at = ? WHERE id = ?",
                (_now(), job_id))

            if is_gpu:
                with self._lock:
                    self._current_gpu_id = job_id
            exit_code = -1
            error_msg = None
            timed_out = False
            orphan_strikes = 0  # consecutive orphan-like observations

            try:
                python = job["python_path"] or "python3"
                script = job["script_path"]
                args = json.loads(job["args"] or "[]")
                extra_env = json.loads(job["env"] or "{}")
                cwd = job["cwd"] or str(Path(script).parent)
                timeout = job["timeout"] or 0

                if not Path(script).is_file():
                    raise FileNotFoundError(f"Script not found: {script}")

                cmd = [python, "-u", script] + args
                proc_env = {**os.environ, "PYTHONUNBUFFERED": "1", **extra_env}

                with open(log_path, "w") as log_file:
                    log_file.write(f"[job-runner] Job {job_id} started at {_now()}\n")
                    log_file.write(f"[job-runner] Script: {script}\n")
                    log_file.write(f"[job-runner] Args: {args}\n")
                    log_file.write(f"[job-runner] Python: {python}\n")
                    log_file.write(f"[job-runner] CWD: {cwd}\n")
                    log_file.write(f"[job-runner] GPU: {bool(job['gpu'])} | Timeout: {timeout or 'none'}s\n")
                    log_file.write(f"[job-runner] {'='*60}\n")
                    log_file.flush()

                    proc = subprocess.Popen(
                        cmd, stdout=log_file, stderr=subprocess.STDOUT,
                        cwd=cwd, env=proc_env,
                    )
                    with self._lock:
                        if is_gpu:
                            self._current_gpu_proc = proc
                        else:
                            self._current_cpu[job_id] = proc

                    # Poll loop — detects OOM-killed children + timeout
                    start_ts = time.time()
                    while True:
                        ret = proc.poll()
                        if ret is not None:
                            exit_code = ret
                            break
                        elapsed_s = time.time() - start_ts
                        # Timeout check
                        if timeout > 0 and elapsed_s > timeout:
                            timed_out = True
                            log_file.write(f"\n[job-runner] TIMEOUT after {timeout}s — sending SIGTERM\n")
                            log_file.flush()
                            proc.terminate()
                            try:
                                proc.wait(timeout=10)
                            except subprocess.TimeoutExpired:
                                log_file.write("[job-runner] SIGKILL after 10s grace\n")
                                proc.kill()
                                proc.wait()
                            exit_code = -15
                            break
                        # Orphan check: main proc alive but children gone AND idle.
                        # Requires 3 consecutive observations (90s) to avoid false
                        # positives from Pool worker respawn gaps.
                        if elapsed_s > 60 and int(elapsed_s) % 30 == 0:
                            try:
                                # Count all descendant processes (children + grandchildren)
                                descendants = _run(f"pgrep -P {proc.pid}", timeout=3)
                                has_children = bool(descendants.strip())
                                stat = _run(f"ps -p {proc.pid} -o %cpu= 2>/dev/null", timeout=3)
                                cpu = float(stat.strip()) if stat.strip() else 0
                                if not has_children and cpu < 0.5:
                                    orphan_strikes += 1
                                    if orphan_strikes >= 3:
                                        log_file.write(f"\n[job-runner] ORPHAN detected: PID {proc.pid} no children for {orphan_strikes*30}s, CPU={cpu}% — killing\n")
                                        log_file.flush()
                                        proc.kill()
                                        proc.wait()
                                        exit_code = -9
                                        error_msg = "Orphaned process (children likely OOM-killed)"
                                        break
                                else:
                                    orphan_strikes = 0
                            except Exception:
                                pass
                        time.sleep(2)

                    log_file.write(f"\n[job-runner] {'='*60}\n")
                    log_file.write(f"[job-runner] Exit code: {exit_code}\n")
                    if timed_out:
                        log_file.write(f"[job-runner] Terminated: timeout ({timeout}s)\n")
                    log_file.write(f"[job-runner] Finished at {_now()}\n")

            except Exception as e:
                error_msg = str(e)
                exit_code = -1
                try:
                    with open(log_path, "a") as f:
                        f.write(f"\n[job-runner] ERROR: {error_msg}\n")
                except Exception:
                    pass

            finally:
                with self._lock:
                    if is_gpu:
                        self._current_gpu_id = None
                        self._current_gpu_proc = None
                    else:
                        self._current_cpu.pop(job_id, None)

                status = "completed" if exit_code == 0 else "failed"
                if timed_out:
                    error_msg = f"Timeout after {job['timeout']}s"
                    status = "failed"

                # Check if cancelled via signal
                if exit_code < 0:
                    check = db_execute(self.conn, "SELECT status FROM jobs WHERE id = ?", (job_id,))
                    if check and check[0]["status"] == "cancelled":
                        status = "cancelled"

                db_insert(self.conn,
                    "UPDATE jobs SET status = ?, finished_at = ?, exit_code = ?, error = ? WHERE id = ?",
                    (status, _now(), exit_code, error_msg, job_id))

                # Retry logic
                if status == "failed" and not timed_out:
                    retry_count = (job.get("retry_count") or 0) + 1
                    max_retries = job.get("max_retries") or 0
                    if retry_count <= max_retries:
                        new_id = f"j_{uuid.uuid4().hex[:8]}"
                        db_insert(self.conn,
                            "INSERT INTO jobs (id,name,script_path,status,gpu,python_path,args,env,cwd,timeout,max_retries,retry_count,callback_url,created_at) "
                            "VALUES (?,?,?,'queued',?,?,?,?,?,?,?,?,?,?)",
                            (new_id, job["name"], job["script_path"], job["gpu"],
                             job["python_path"], job["args"], job["env"], job["cwd"],
                             job["timeout"], job["max_retries"], retry_count,
                             job.get("callback_url", ""), _now()))
                        self.submit(new_id, bool(job["gpu"]))
                        try:
                            with open(log_path, "a") as f:
                                f.write(f"[job-runner] Retry {retry_count}/{max_retries} -> {new_id}\n")
                        except Exception:
                            pass

                # Callback
                callback_url = job.get("callback_url", "").strip()
                if callback_url:
                    _fire_callback(callback_url, job_id, status, exit_code, error_msg)


def _fire_callback(url: str, job_id: str, status: str, exit_code: int, error: str | None):
    try:
        payload = json.dumps({"job_id": job_id, "status": status, "exit_code": exit_code, "error": error}).encode()
        req = Request(url, data=payload, headers={"Content-Type": "application/json"}, method="POST")
        urlopen(req, timeout=10)
    except Exception as e:
        print(f"[job-runner] callback failed for {job_id}: {e}")


# ── GPU Status ────────────────────────────────────────────────


def get_gpu_status(runner: JobRunner) -> dict:
    result = {
        "locked": runner.current_job_id is not None,
        "currentJob": runner.current_job_id,
        "runningJobs": runner.running_jobs,
        "queueDepth": runner.queue_depth,
        "gpu": None,
        "processes": [],
    }

    out = _run(
        "nvidia-smi --query-gpu=utilization.gpu,temperature.gpu,memory.used,memory.total "
        "--format=csv,noheader,nounits 2>/dev/null"
    )
    if out:
        parts = [p.strip() for p in out.split(",")]
        if len(parts) >= 4:
            try:
                result["gpu"] = {
                    "utilization": int(parts[0]),
                    "temperature": int(parts[1]),
                    "vramUsed": int(parts[2]),
                    "vramTotal": int(parts[3]),
                }
            except ValueError:
                pass

    procs = _run(
        "nvidia-smi --query-compute-apps=pid,process_name,used_memory "
        "--format=csv,noheader,nounits 2>/dev/null"
    )
    if procs:
        for line in procs.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 3:
                try:
                    result["processes"].append({
                        "pid": int(parts[0]),
                        "name": parts[1],
                        "memMB": int(parts[2]),
                    })
                except ValueError:
                    pass

    return result


# ── HTTP Handler ──────────────────────────────────────────────


class Handler(BaseHTTPRequestHandler):
    conn: sqlite3.Connection
    runner: JobRunner

    def _check_auth(self) -> bool:
        if not AUTH_TOKEN:
            return True
        auth = self.headers.get("Authorization", "")
        if auth == f"Bearer {AUTH_TOKEN}":
            return True
        self._json(401, {"error": "unauthorized"})
        return False

    def do_GET(self):
        if not self._check_auth():
            return
        path = self.path.split("?")[0]
        params = _parse_qs(self.path)

        if path == "/health":
            self._json(200, {"status": "ok", "service": "job-runner"})

        elif path == "/jobs":
            status_filter = params.get("status")
            limit = int(params.get("limit", "50"))
            if status_filter:
                rows = db_execute(self.conn,
                    "SELECT * FROM jobs WHERE status = ? ORDER BY created_at DESC LIMIT ?",
                    (status_filter, limit))
            else:
                rows = db_execute(self.conn,
                    "SELECT * FROM jobs ORDER BY created_at DESC LIMIT ?",
                    (limit,))
            for row in rows:
                _enrich_job(row)
            self._json(200, {"jobs": rows})

        elif path.startswith("/jobs/") and "/log" in path:
            job_id = path.split("/")[2]
            log_path = LOGS_DIR / f"{job_id}.log"
            if not log_path.exists():
                self._json(200, {"lines": [], "total": 0})
            else:
                lines = log_path.read_text().splitlines()
                total = len(lines)
                if "offset" in params:
                    offset = int(params.get("offset", "0"))
                    limit = int(params.get("limit", "100"))
                    result_lines = lines[offset:offset + limit]
                else:
                    tail = int(params.get("tail", "200"))
                    result_lines = lines[-tail:] if tail < total else lines
                self._json(200, {"lines": result_lines, "total": total})

        elif path.startswith("/jobs/"):
            job_id = path.split("/")[2]
            rows = db_execute(self.conn, "SELECT * FROM jobs WHERE id = ?", (job_id,))
            if not rows:
                self._json(404, {"error": "job not found"})
            else:
                row = rows[0]
                _enrich_job(row)
                self._json(200, {"job": row})

        elif path == "/gpu":
            self._json(200, get_gpu_status(self.runner))

        else:
            self._json(404, {"error": "not found"})

    def do_POST(self):
        if not self._check_auth():
            return
        path = self.path.split("?")[0]

        if path == "/jobs":
            try:
                body = self._read_body()
                data = json.loads(body)
                name = data.get("name", "").strip()
                script_path = data.get("script_path", "").strip()
                gpu = bool(data.get("gpu", True))
                python_path = data.get("python_path", "python3").strip()
                args = data.get("args", [])
                env = data.get("env", {})
                cwd = data.get("cwd", "").strip()
                timeout = int(data.get("timeout", 0))
                max_retries = int(data.get("max_retries", 0))
                callback_url = data.get("callback_url", "").strip()

                if not name:
                    self._json(400, {"error": "name is required"})
                    return
                if not script_path:
                    self._json(400, {"error": "script_path is required"})
                    return
                if not Path(script_path).is_file():
                    self._json(400, {"error": f"script not found: {script_path}"})
                    return
                if not isinstance(args, list):
                    self._json(400, {"error": "args must be an array"})
                    return
                if not isinstance(env, dict):
                    self._json(400, {"error": "env must be an object"})
                    return

                job_id = f"j_{uuid.uuid4().hex[:8]}"
                db_insert(self.conn,
                    "INSERT INTO jobs (id,name,script_path,status,gpu,python_path,args,env,cwd,timeout,max_retries,retry_count,callback_url,created_at) "
                    "VALUES (?,?,?,'queued',?,?,?,?,?,?,?,0,?,?)",
                    (job_id, name, script_path, int(gpu), python_path,
                     json.dumps(args), json.dumps(env), cwd,
                     timeout, max_retries, callback_url, _now()))

                self.runner.submit(job_id, gpu)

                rows = db_execute(self.conn, "SELECT * FROM jobs WHERE id = ?", (job_id,))
                self._json(201, {"job": rows[0]})

            except json.JSONDecodeError:
                self._json(400, {"error": "invalid JSON"})
            except Exception as e:
                self._json(500, {"error": str(e)})

        elif path.startswith("/jobs/") and path.endswith("/cancel"):
            job_id = path.split("/")[2]
            rows = db_execute(self.conn, "SELECT * FROM jobs WHERE id = ?", (job_id,))
            if not rows:
                self._json(404, {"error": "job not found"})
                return
            if rows[0]["status"] not in ("queued", "running"):
                self._json(400, {"error": f"cannot cancel job in '{rows[0]['status']}' state"})
                return
            ok = self.runner.cancel(job_id)
            self._json(200, {"ok": ok})

        elif path == "/jobs/cleanup":
            params = _parse_qs(self.path)
            days = int(params.get("days", "7"))
            cutoff = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() - days * 86400))
            old = db_execute(self.conn,
                "SELECT id FROM jobs WHERE status IN ('completed','failed','cancelled') AND finished_at < ?",
                (cutoff,))
            cleaned = 0
            for row in old:
                log_path = LOGS_DIR / f"{row['id']}.log"
                if log_path.exists():
                    log_path.unlink()
                    cleaned += 1
            self._json(200, {"cleaned": cleaned, "cutoff": cutoff})

        else:
            self._json(404, {"error": "not found"})

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
        self.end_headers()

    def _read_body(self) -> bytes:
        length = int(self.headers.get("Content-Length", 0))
        return self.rfile.read(length)

    def _json(self, code: int, data: dict):
        body = json.dumps(data).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt, *args):
        if args and "200" not in str(args[1]) and "201" not in str(args[1]):
            super().log_message(fmt, *args)


# ── Helpers ───────────────────────────────────────────────────


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _run(cmd: str, timeout: int = 5) -> str:
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return r.stdout.strip()
    except Exception:
        return ""


def _parse_qs(url: str) -> dict[str, str]:
    if "?" not in url:
        return {}
    qs = url.split("?", 1)[1]
    result = {}
    for pair in qs.split("&"):
        if "=" in pair:
            k, v = pair.split("=", 1)
            result[k] = v
    return result


def _calc_duration(job: dict) -> float | None:
    if not job.get("started_at"):
        return None
    start = _parse_iso(job["started_at"])
    if not start:
        return None
    if job.get("finished_at"):
        end = _parse_iso(job["finished_at"])
        return round(end - start, 1) if end else None
    return round(time.time() - start, 1)


def _parse_iso(s: str) -> float | None:
    try:
        return time.mktime(time.strptime(s, "%Y-%m-%dT%H:%M:%SZ")) - time.timezone
    except Exception:
        return None


def _parse_progress(job_id: str, started_at: str | None) -> dict | None:
    log_path = LOGS_DIR / f"{job_id}.log"
    if not log_path.exists() or not started_at:
        return None
    try:
        text = log_path.read_text()
        matches = re.findall(r'\[progress\s+(\d+)(?:/(\d+)|%)\]', text, re.IGNORECASE)
        if not matches:
            return None
        last = matches[-1]
        if last[1]:
            current, total = int(last[0]), int(last[1])
            pct = (current / total * 100) if total > 0 else 0
        else:
            pct = float(last[0])
            current, total = int(pct), 100

        start = _parse_iso(started_at)
        eta = None
        if start and pct > 0:
            elapsed = time.time() - start
            eta = round(elapsed / pct * (100 - pct))

        return {"percent": round(pct, 1), "current": current, "total": total, "etaSeconds": eta}
    except Exception:
        return None


def _count_log_lines(job_id: str) -> int:
    log_path = LOGS_DIR / f"{job_id}.log"
    if not log_path.exists():
        return 0
    try:
        with open(log_path) as f:
            return sum(1 for _ in f)
    except Exception:
        return 0


def _enrich_job(row: dict) -> None:
    row["duration"] = _calc_duration(row)
    row["logLines"] = _count_log_lines(row["id"])
    if row["status"] == "running":
        row["progress"] = _parse_progress(row["id"], row.get("started_at"))
    else:
        row["progress"] = None


# ── Main ──────────────────────────────────────────────────────


if __name__ == "__main__":
    conn = init_db()
    runner = JobRunner(conn)

    Handler.conn = conn
    Handler.runner = runner

    server = HTTPServer(("0.0.0.0", PORT), Handler)
    print(f"[job-runner] listening on :{PORT}")
    print(f"  DB:      {DB_PATH}")
    print(f"  Scripts: {SCRIPTS_DIR}")
    print(f"  Logs:    {LOGS_DIR}")
    print(f"  Auth:    {'enabled' if AUTH_TOKEN else 'disabled'}")
    print(f"  Workers: 1 GPU (serial) + {MAX_CPU_WORKERS} CPU (parallel)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[job-runner] stopped")
        server.server_close()
        conn.close()
