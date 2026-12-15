"""HTTP render service. Meant to sit on a private address (docker bridge / localhost) behind an
authenticated MCP front door (n8n). Only private-network callers are accepted.

GET  /health                 ok + queue length
GET  /guide                  recipe guide (markdown)
GET  /sets                   ready-made sets and their marks
GET  /moves?q=run&limit=12   motion library search (built-in and saved custom moves)
GET  /poses                  custom-motion building blocks: controls, poses, gestures, hand shapes, reach anchors
POST /preview_move {"move": {...}}  -> stick-figure sheet + GIF + text report of one move (a few seconds, no Blender)
POST /moves/save   {"name", "base", "layers", "desc", "tags"}  -> saves a custom move for any recipe to use
POST /plan    {"recipe": {...}}   -> checks report (~20 s, no render)
POST /render  {"recipe": {...}}   -> {"job": id}  (queued, one render at a time)
GET  /jobs/{id}              status, progress, report, file list
GET  /files/{id}/{name}      a result file
"""
import ipaddress
import json
import os
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse

from . import library, rig
from .sets import SETS

DATA = os.environ.get("PREVIZ_DATA", "/data")
JOBS = os.path.join(DATA, "jobs")
KEEP_DAYS = float(os.environ.get("PREVIZ_KEEP_DAYS", "7"))              # whole job folders (reports, json)
VIDEO_HOURS = float(os.environ.get("PREVIZ_KEEP_VIDEO_HOURS", "48"))     # videos, GIFs and images
CLEAN_EVERY_S = 3600
ALLOW_PUBLIC = os.environ.get("PREVIZ_ALLOW_PUBLIC") == "1"
VERSION = os.environ.get("PREVIZ_VERSION", "dev")
PUBLIC_BASE = os.environ.get("PREVIZ_PUBLIC_BASE", "").rstrip("/")   # where /files is exposed to people (e.g. an n8n webhook)
os.makedirs(JOBS, exist_ok=True)

app = FastAPI(title="previz", version="0.1.0")
q = queue.Queue()
plan_slots = threading.Semaphore(2)
FILES = {"preview.mp4", "depth.mp4", "pose.mp4", "combo.mp4", "sheet.jpg", "room.png", "room_pose.png", "report.json", "recipe.json",
         "move_sheet.png", "move.gif", "move.json"}


@app.middleware("http")
async def private_only(request: Request, call_next):
    if not ALLOW_PUBLIC:
        try:
            ip = ipaddress.ip_address(request.client.host)
            if not (ip.is_private or ip.is_loopback):
                return JSONResponse({"error": "forbidden"}, status_code=403)
        except Exception:
            return JSONResponse({"error": "forbidden"}, status_code=403)
    return await call_next(request)


def _status(job):
    p = os.path.join(JOBS, job, "status.json")
    if not os.path.exists(p):
        return None
    try:
        return json.load(open(p))
    except Exception:
        return None


def _write(job, **kw):
    d = os.path.join(JOBS, job)
    st = _status(job) or {}
    st.update(kw)
    tmp = os.path.join(d, "status.tmp")
    json.dump(st, open(tmp, "w"))
    os.replace(tmp, os.path.join(d, "status.json"))
    return st


def _run(recipe, out, mode, on_progress=None, timeout=900):
    os.makedirs(out, exist_ok=True)
    rp = os.path.join(out, "recipe.json")
    json.dump(recipe, open(rp, "w"), indent=1)
    p = subprocess.Popen([sys.executable, "-m", "previz", "run", rp, "--out", out, "--mode", mode],
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=os.path.dirname(os.path.dirname(__file__)))
    report, err, tail = None, None, []
    t0 = time.time()
    for line in p.stdout:
        if line.startswith("PROGRESS ") and on_progress:
            on_progress(float(line.split()[1]))
        elif line.startswith("REPORT "):
            report = json.loads(line[7:])
        elif line.startswith('{"error"'):
            err = json.loads(line)["error"]
        else:
            tail = (tail + [line.rstrip()])[-15:]
        if time.time() - t0 > timeout:
            p.kill(); err = "render took too long and was stopped"
            break
    p.wait()
    if report is None and err is None:
        err = "engine failed: " + " | ".join(l for l in tail if l and "Saved:" not in l and "Fra:" not in l)[-600:]
    return report, err


HEAVY = (".mp4", ".gif", ".png", ".jpg", ".webm")


def _cleanup():
    """Hourly: delete job videos/images after VIDEO_HOURS, whole jobs after KEEP_DAYS, stray plan folders after 1 h."""
    now, freed, jobs_gone = time.time(), 0, 0
    for j in os.listdir(JOBS):
        d = os.path.join(JOBS, j)
        if j == BUSY.get("job"):
            continue
        try:
            st = _status(j) or {}
            if st.get("status") in ("queued", "rendering"):
                continue
            age = now - float(st.get("finished") or os.path.getmtime(d))
            if age > KEEP_DAYS * 86400:
                freed += _size(d); shutil.rmtree(d, ignore_errors=True); jobs_gone += 1
                continue
            if age > VIDEO_HOURS * 3600:
                for root, dirs, files in os.walk(d):
                    for f in files:
                        if f.endswith(HEAVY):
                            p = os.path.join(root, f)
                            freed += os.path.getsize(p); os.remove(p)
                for sub in ("depth_frames", "pose_frames", "combo_frames"):
                    shutil.rmtree(os.path.join(d, sub), ignore_errors=True)
                if not st.get("files_expired"):
                    _write(j, files_expired=True)
        except Exception:
            pass
    for f in os.listdir(DATA):
        p = os.path.join(DATA, f)
        try:
            if f.startswith("plan_") and now - os.path.getmtime(p) > 3600:
                freed += _size(p); shutil.rmtree(p, ignore_errors=True)
        except Exception:
            pass
    CLEAN.update(last=now, freed_mb=round(freed / 1e6, 1), jobs_removed=jobs_gone)
    return CLEAN


def _size(d):
    tot = 0
    for root, _, files in os.walk(d):
        for f in files:
            try:
                tot += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return tot


CLEAN = {"last": None}


def janitor():
    while True:
        try:
            _cleanup()
        except Exception:
            pass
        time.sleep(CLEAN_EVERY_S)


BUSY = {"job": None}


def _mark_orphans():
    """Jobs left queued/rendering by a previous run of the server (e.g. an update) are marked failed."""
    for j in os.listdir(JOBS):
        st = _status(j)
        if st and st.get("status") in ("queued", "rendering"):
            _write(j, status="failed", error="the service restarted (update) before this render finished; please render again",
                   finished=time.time())


def worker():
    while True:
        job, recipe = q.get()
        BUSY["job"] = job
        try:
            _write(job, status="rendering", started=time.time(), progress=0.0)
            rep, err = _run(recipe, os.path.join(JOBS, job), "render",
                            on_progress=lambda x: _write(job, progress=round(x, 3)))
            if err:
                _write(job, status="failed", error=err, finished=time.time())
            else:
                _write(job, status="done", progress=1.0, report=rep, finished=time.time())
        except Exception as e:
            _write(job, status="failed", error=str(e)[:500], finished=time.time())
        finally:
            BUSY["job"] = None
            q.task_done()


_mark_orphans()
threading.Thread(target=worker, daemon=True).start()
threading.Thread(target=janitor, daemon=True).start()


@app.get("/health")
def health():
    du = shutil.disk_usage(DATA)
    return {"ok": True, "queued": q.qsize(), "busy": BUSY["job"] is not None or q.qsize() > 0, "version": VERSION,
            "disk_free_gb": round(du.free / 1e9, 1),
            "cleanup": {"videos_kept_hours": VIDEO_HOURS, "jobs_kept_days": KEEP_DAYS, "runs": "hourly",
                        "last_run_utc": time.strftime("%Y-%m-%d %H:%M", time.gmtime(CLEAN["last"])) if CLEAN.get("last") else None,
                        "last_freed_mb": CLEAN.get("freed_mb"), "last_jobs_removed": CLEAN.get("jobs_removed")}}


@app.get("/guide", response_class=PlainTextResponse)
def guide():
    return open(os.path.join(os.path.dirname(__file__), "RECIPE.md")).read()


@app.get("/sets")
def sets():
    return SETS


@app.get("/moves")
def moves(q: str = "", limit: int = 12):
    return library.search(q, limit=max(1, min(50, limit)))


@app.post("/plan")
def plan(body: dict):
    recipe = body.get("recipe", body)
    with plan_slots:
        d = tempfile.mkdtemp(prefix="plan_", dir=DATA)
        try:
            rep, err = _run(recipe, d, "plan", timeout=240)
        finally:
            shutil.rmtree(d, ignore_errors=True)
    if err:
        raise HTTPException(400, err)
    return rep


@app.post("/render")
def render(body: dict):
    recipe = body.get("recipe", body)
    from .engine import normalize, RecipeError
    try:
        normalize(recipe)
    except RecipeError as e:
        raise HTTPException(400, str(e))
    except Exception as e:
        raise HTTPException(400, f"bad recipe: {e}")
    job = uuid.uuid4().hex
    os.makedirs(os.path.join(JOBS, job))
    _write(job, status="queued", queued=time.time(), position=q.qsize() + 1)
    q.put((job, recipe))
    return {"job": job, "status": "queued", "position": q.qsize()}


@app.get("/jobs/{job}")
def job_status(job: str):
    if not job.isalnum():
        raise HTTPException(404, "no such job")
    st = _status(job)
    if st is None:
        raise HTTPException(404, "no such job (jobs are kept 7 days)")
    st = dict(st, job=job)
    if st.get("status") == "done":
        st["files"] = [f for f in sorted(FILES) if os.path.exists(os.path.join(JOBS, job, f))]
        if PUBLIC_BASE:
            st["links"] = {f: f"{PUBLIC_BASE}/{job}/{f}" for f in st["files"]}
        if st.get("files_expired"):
            st["hint"] = f"videos and images are deleted {VIDEO_HOURS:g} h after a render to save disk; render the recipe again to get them back"
    elif st.get("status") in ("queued", "rendering"):
        st["hint"] = "rendering takes about 1-2 minutes per 8 s shot; check again in 30-60 s"
    return st


@app.get("/files/{job}/{name}")
def files(job: str, name: str):
    if not job.isalnum() or name not in FILES:
        raise HTTPException(404, "not found")
    p = os.path.join(JOBS, job, name)
    if not os.path.exists(p):
        raise HTTPException(404, "not found")
    return FileResponse(p)


@app.get("/poses")
def poses():
    return {
        "how": rig.__doc__,
        "poses": {k: v["desc"] for k, v in rig.POSES.items()},
        "gestures": {k: v["desc"] for k, v in rig.GESTURES.items()},
        "hand_shapes": list(rig.SHAPES),
        "reach_anchors": rig.ANCHORS,
        "limits": {f"{g}.{k}": list(v) for (g, k), v in rig.LIMITS.items()},
    }


def _move_entry(body):
    m = body.get("move", body)
    m = {"move": m} if isinstance(m, str) else dict(m)
    m.setdefault("move", "stand")
    if not library.exists(m["move"]):
        raise HTTPException(400, f"unknown move '{m['move']}'. Use search_moves, or base a custom move on 'stand'.")
    if "duration" in m and not 0.5 <= float(m["duration"]) <= 15:
        raise HTTPException(400, "duration must be 0.5 to 15 seconds")
    if "speed" in m and not 0.25 <= float(m["speed"]) <= 4:
        raise HTTPException(400, "speed must be 0.25 to 4")
    return m


@app.post("/preview_move")
def preview_move(body: dict):
    from .preview import preview
    m = _move_entry(body)
    job = uuid.uuid4().hex
    d = os.path.join(JOBS, job)
    os.makedirs(d)
    try:
        with plan_slots:
            rep = preview(m, d, samples=min(12, max(4, int(body.get("samples", 8)))))
    except ValueError as e:
        shutil.rmtree(d, ignore_errors=True)
        raise HTTPException(400, str(e))
    if len(rep["at_keys"]) > 14:
        rep["at_keys"] = rep["at_keys"][:: -(-len(rep["at_keys"]) // 14)]
    json.dump(dict(rep, entry=m), open(os.path.join(d, "move.json"), "w"), indent=1)
    _write(job, status="done", kind="preview", finished=time.time())
    rep = dict(rep, job=job)
    if PUBLIC_BASE:
        rep["links"] = {f: f"{PUBLIC_BASE}/{job}/{f}" for f in rep["files"]}
    return rep


@app.post("/moves/save")
def save_move(body: dict):
    try:
        return {"saved": library.save_custom(body),
                "use": "put {\"move\": \"%s\"} in an actor's moves; add more \"layers\" there to adjust it per shot" % body.get("name")}
    except ValueError as e:
        raise HTTPException(400, str(e))
