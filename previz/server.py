"""HTTP render service. Meant to sit on a private address (docker bridge / localhost) behind an
authenticated MCP front door (n8n). Only private-network callers are accepted.

GET  /health                 ok + queue length
GET  /guide                  recipe guide (markdown)
GET  /sets                   ready-made sets and their marks
GET  /catalog/props?q=red sofa&category=&limit=30   search ~1,100 grey-box props (name, size, category)
GET  /catalog/sets?q=cafe&limit=10   search ~400 catalog sets (desc, size, marks, objects)
GET  /catalog/set?name=cafe | /catalog/categories   one set's full placement list | prop categories
GET  /moves?q=run&limit=12   motion library search (built-in and saved custom moves)
GET  /poses                  custom-motion building blocks: controls, poses, gestures, hand shapes, reach anchors
POST /preview_move {"move": {...}}  -> stick-figure sheet + GIF + text report of one move (a few seconds, no Blender)
POST /moves/save   {"name", "base", "layers", "desc", "tags"}  -> saves a custom move for any recipe to use
GET  /moves/{name}           one move's definition (custom moves include base + layers)
GET  /studio                 the director UI (one HTML page; reached through an n8n webhook proxy)
POST /scene_data {"recipe"}  -> set meshes, actors' joints per frame, camera per frame, keys (for the UI)
POST /pose_frames {"move"}   -> one move's joints per frame in her own frame (fast pose editing)
GET  /shots[?project=] | /shots/{name}  saved shots;  POST /shots/save {"name", "recipe", "desc"?, "project"?}
GET  /library[?project=]     saved projects, sets, characters, props (+ shots);  GET /library/{kind}/{name}
POST /library/{kind}/save {"name", "desc"?, "project"?, "data"}   kind: sets | characters | props | projects
POST /library/{kind}/{name}/archive   move an item out of the library (kept, not deleted)
GET  /notes/{shot}           frame-exact notes on a shot;  POST /notes/{shot} {"frame", "text", "actor"?}
POST /notes/{shot}/resolve {"id", "resolved"}
POST /plan    {"recipe": {...}}   -> checks report (~20 s, no render)
POST /render  {"recipe": {...}}   -> {"job": id}  (queued, one render at a time)
POST /director/prompt {instruction, recipe, actor?, t?, history?, problems?, project?, provider?} -> {provider, request}
POST /director/parse {completion}  -> {say, recipe, problems}  (the n8n proxy does the model call between)
POST /clips/start {job, images:[{data: base64}], start, look, ...} -> {clip}  stage 2 final video (n8n makes it on WaveSpeed)
GET  /clips[?job=] | /clips/defaults?job= | /clips/{clip} | /clips/{clip}/spec;  POST /clips/{clip}/status, /clips/{clip}/file?name=,
     /clips/{clip}/prompt_request {urls}, /clips/{clip}/prompt_answer {completion}  (director AI writes the prompts)
GET  /jobs/{id}              status, progress, report, file list
GET  /files/{id}/{name}      a result file
"""
import ipaddress
import json
import os
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse

from . import assets, clips, library, rig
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
         "move_sheet.png", "move.gif", "move.json", "clay.mp4", "first_clay.png", "room_clay.png"}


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
            if st.get("status") in ("queued", "rendering", "making"):
                continue
            age = now - float(st.get("finished") or os.path.getmtime(d))
            if age > KEEP_DAYS * 86400:
                freed += _size(d); shutil.rmtree(d, ignore_errors=True); jobs_gone += 1
                continue
            if age > VIDEO_HOURS * 3600 and not j.startswith("clip"):   # final videos stay until the folder goes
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
LAST = {}       # the last finished render, for /health (a quick live check without knowing the job id)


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
                            on_progress=lambda x: _write(job, progress=round(x, 3)), timeout=2700)   # clay pass makes renders longer
            if err:
                _write(job, status="failed", error=err, finished=time.time())
            else:
                _write(job, status="done", progress=1.0, report=rep, finished=time.time())
        except Exception as e:
            _write(job, status="failed", error=str(e)[:500], finished=time.time())
        finally:
            st = _status(job) or {}
            LAST.clear()
            LAST.update(job=job, status=st.get("status"), seconds=round(time.time() - float(st.get("started") or time.time())),
                        bodies=(st.get("report") or {}).get("bodies"), error=(st.get("error") or "")[:200] or None)
            BUSY["job"] = None
            q.task_done()


_mark_orphans()
threading.Thread(target=worker, daemon=True).start()
threading.Thread(target=janitor, daemon=True).start()


@app.get("/health")
def health():
    du = shutil.disk_usage(DATA)
    return {"ok": True, "queued": q.qsize(), "busy": BUSY["job"] is not None or q.qsize() > 0, "version": VERSION,
            "disk_free_gb": round(du.free / 1e9, 1), "last_render": LAST or None,
            "cleanup": {"videos_kept_hours": VIDEO_HOURS, "jobs_kept_days": KEEP_DAYS, "runs": "hourly",
                        "last_run_utc": time.strftime("%Y-%m-%d %H:%M", time.gmtime(CLEAN["last"])) if CLEAN.get("last") else None,
                        "last_freed_mb": CLEAN.get("freed_mb"), "last_jobs_removed": CLEAN.get("jobs_removed")}}


@app.get("/guide", response_class=PlainTextResponse)
def guide():
    return open(os.path.join(os.path.dirname(__file__), "RECIPE.md")).read()


@app.get("/sets")
def sets():
    return SETS


@app.get("/catalog/props")
def catalog_props(q: str = "", category: str = "", limit: int = 30):
    from . import catalog
    return catalog.search_props(q, category=category or None, limit=max(1, min(300, limit)))


@app.get("/catalog/sets")
def catalog_sets(q: str = "", limit: int = 10):
    from . import catalog
    return catalog.search_sets(q, limit=max(1, min(100, limit)))


@app.get("/catalog/set")
def catalog_set(name: str):
    from . import catalog
    if not catalog.set_has(name):
        raise HTTPException(404, "no such catalog set")
    return catalog.set_spec(name)


@app.get("/catalog/categories")
def catalog_categories():
    from . import catalog
    return {"props": len(catalog.PROPS), "sets": len(catalog.SET_NAMES), "categories": catalog.categories(),
            "set_templates": sorted(catalog.T), "set_names": list(catalog.SET_NAMES)}


@app.get("/moves")
def moves(q: str = "", limit: int = 12):
    return library.search(q, limit=max(1, min(1000, limit)))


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
    clip_file = job.startswith("clip") and (name in clips.SAVE_NAMES or re.fullmatch(r"ref_\d{1,2}\.(jpg|png|webp)", name))
    if not job.isalnum() or not (name in FILES or clip_file):
        raise HTTPException(404, "not found")
    p = os.path.join(JOBS, job, name)
    if not os.path.exists(p):
        raise HTTPException(404, "not found")
    return FileResponse(p)


# ---------------------------------------------------------------- stage 2: final video (clips.py; n8n does the paid calls)

def _clip_call(fn, *a):
    try:
        return fn(JOBS, *a)
    except clips.ClipError as e:
        raise HTTPException(400, str(e))


@app.get("/clips")
def clips_list(job: str = ""):
    return clips.list_clips(JOBS, job or None)


@app.get("/clips/defaults")
def clips_defaults(job: str, look: str = "", n: int = 1, start: str = "seedream", resolution: str = "768p"):
    d = _clip_call(clips.default_prompts, job, look, max(1, min(8, n)), start)
    d["estimate_usd"] = clips.estimate(d["duration"], resolution, start)
    d["rates"] = clips.RATE
    return d


@app.post("/clips/start")
def clips_start(body: dict):
    return _clip_call(clips.start, body)


@app.get("/clips/{clip}")
def clips_get(clip: str):
    return _clip_call(clips.get, clip)


@app.get("/clips/{clip}/spec")
def clips_spec(clip: str):
    return _clip_call(clips.spec, clip)


@app.post("/clips/{clip}/status")
def clips_status(clip: str, body: dict):
    return _clip_call(clips.status, clip, body)


@app.post("/clips/{clip}/prompt_request")
def clips_prompt_request(clip: str, body: dict):
    return _clip_call(clips.prompt_request, clip, body)


@app.post("/clips/{clip}/prompt_answer")
def clips_prompt_answer(clip: str, body: dict):
    return _clip_call(clips.prompt_answer, clip, body)


@app.post("/clips/{clip}/file")
async def clips_file(clip: str, name: str, request: Request):
    data = await request.body()
    return _clip_call(clips.save_file, clip, name, data)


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


# ---------------------------------------------------------------- studio (director UI)

SHOTS = os.path.join(DATA, "shots")
NOTES = os.path.join(DATA, "notes")
os.makedirs(SHOTS, exist_ok=True); os.makedirs(NOTES, exist_ok=True)
_notes_lock = threading.Lock()


def _shot_name(name):
    if not library.NAME_OK.match(name or ""):
        raise HTTPException(400, "shot name must be 3-41 characters: lowercase letters, digits and _ (start with a letter)")
    return name


STATIC = {"three.module.min.js": "text/javascript", "OrbitControls.js": "text/javascript", "LICENSE-three.txt": "text/plain",
          "GLTFLoader.js": "text/javascript", "BufferGeometryUtils.js": "text/javascript"}
FIG_NAME = re.compile(r"^fig/([a-z0-9-]{2,40})\.glb$")


def figures():
    """Character bodies for the viewer (Mesh2Motion, CC0): {name: label} and the default order."""
    return json.load(open(os.path.join(os.path.dirname(__file__), "m2m", "figures.json")))


@app.get("/studio")
def studio(p: str = ""):
    """The director UI. ?p=/static/<file> serves its scripts (so one proxied address carries everything)."""
    from fastapi.responses import HTMLResponse, Response
    here = os.path.dirname(__file__)
    if p.startswith("/static/"):
        name = p[len("/static/"):]
        fm = FIG_NAME.match(name)
        if fm and fm.group(1) in figures()["figures"]:
            return Response(open(os.path.join(here, "m2m", "figures", fm.group(1) + ".glb"), "rb").read(),
                            media_type="model/gltf-binary", headers={"Cache-Control": "public, max-age=86400"})
        if name not in STATIC:
            raise HTTPException(404, "not found")
        return Response(open(os.path.join(here, "static", name), "rb").read(), media_type=STATIC[name],
                        headers={"Cache-Control": "public, max-age=86400"})
    return HTMLResponse(open(os.path.join(here, "studio.html")).read())


@app.get("/static/{name:path}")
def static_file(name: str):
    """The studio's scripts and character bodies, also at /static/<file> (what the n8n proxy asks for)."""
    return studio("/static/" + name)


@app.get("/figures")
def list_figures():
    """Character bodies an actor can wear in the viewer ("figure" on an actor). Low-poly people from Mesh2Motion (CC0)."""
    f = figures()
    return dict(figures=[dict(name=k, label=v) for k, v in f["figures"].items()], defaults=f["defaults"], credit=f["credit"])


@app.get("/moves/{name}")
def move_def(name: str):
    d = library.custom_moves().get(name)
    if d:
        return dict(d, custom=True)
    m = library.MOVES.get(name)
    if m is None:
        raise HTTPException(404, "no such move")
    return dict(name=name, desc=m["desc"], tags=m["tags"], travels=m["travel"], custom=False)


@app.post("/scene_data")
def scene_data(body: dict):
    recipe = body.get("recipe", body)
    with plan_slots:
        d = tempfile.mkdtemp(prefix="plan_", dir=DATA)
        try:
            rep, err = _run(recipe, d, "data", timeout=240)
            if err:
                raise HTTPException(400, err)
            return JSONResponse(json.load(open(os.path.join(d, "scene.json"))))
        finally:
            shutil.rmtree(d, ignore_errors=True)


@app.post("/director/prompt")
def director_prompt(body: dict):
    from . import director
    try:
        return director.build_request(body)
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.get("/director/models")
def director_models():
    from . import director
    return {"default": director.PROVIDER, "models": [dict(provider=k, **v) for k, v in director.PROVIDERS.items()]}


@app.post("/director/parse")
def director_parse(body: dict):
    from . import director
    try:
        return director.parse(body)
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.post("/director/ask")
def director_ask(body: dict):
    """Normally answered by the n8n proxy (it holds the model key). For local tests only, set
    PREVIZ_DIRECTOR_TEST_URL to an OpenAI-style chat endpoint without auth."""
    from . import director
    url = os.environ.get("PREVIZ_DIRECTOR_TEST_URL")
    if not url:
        raise HTTPException(501, "The director runs through the n8n Studio proxy (it holds the model key).")
    import urllib.request
    try:
        req = director.build_request(body)
    except ValueError as e:
        raise HTTPException(400, str(e))
    r = urllib.request.Request(url, json.dumps(req["request"]).encode(), {"Content-Type": "application/json"})
    comp = json.load(urllib.request.urlopen(r, timeout=180))
    try:
        return director.parse({"completion": comp})
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.post("/pose_frames")
def pose_frames(body: dict):
    from .preview import Mover
    from .scene import B
    m = _move_entry(body)
    fps = int(body.get("fps", 24))
    try:
        mv = Mover(m, float(body.get("height", 1.70)))
    except ValueError as e:
        raise HTTPException(400, str(e))
    L = min(15.0, max(0.5, float(body.get("duration") or mv.length)))
    frames = []
    for f in range(int(L * fps) + 1):
        b, h, hc, _ = mv.points(f / fps)
        pts = [B(p) for p in b] + [B(p) for p in h.reshape(-1, 3)] + [B(hc)]
        frames.append([round(c, 3) for p in pts for c in p])
    return {"fps": fps, "frames": frames, "warnings": sorted(mv.rig.warn)}


@app.get("/shots")
def shots_list(project: str = ""):
    out = []
    for fn in sorted(os.listdir(SHOTS)):
        if fn.endswith(".json"):
            try:
                d = json.load(open(os.path.join(SHOTS, fn)))
                if project and d.get("project") != project:
                    continue
                out.append(dict(name=d["name"], desc=d.get("desc", ""), saved=d.get("saved"), project=d.get("project"),
                                open_notes=sum(1 for n in _notes(d["name"]) if not n.get("resolved"))))
            except Exception:
                pass
    return out


@app.get("/shots/{name}")
def shot_get(name: str):
    p = os.path.join(SHOTS, _shot_name(name) + ".json")
    if not os.path.exists(p):
        raise HTTPException(404, "no such shot")
    d = json.load(open(p))
    d["notes"] = _notes(name)
    return d


@app.post("/shots/save")
def shot_save(body: dict):
    name = _shot_name(body.get("name"))
    recipe = body.get("recipe")
    from .engine import normalize, RecipeError
    try:
        normalize(recipe)
    except RecipeError as e:
        raise HTTPException(400, str(e))
    except Exception as e:
        raise HTTPException(400, f"bad recipe: {e}")
    if len(json.dumps(recipe)) > 200000:
        raise HTTPException(400, "recipe too large")
    if not os.path.exists(os.path.join(SHOTS, name + ".json")) and len(os.listdir(SHOTS)) >= 1000:
        raise HTTPException(400, "1000 shots saved already")
    p = os.path.join(SHOTS, name + ".json")
    old = json.load(open(p)) if os.path.exists(p) else {}
    project = body.get("project", old.get("project")) or None
    if project and assets.get("projects", project) is None:
        raise HTTPException(400, f"no project named '{project}'")
    d = dict(name=name, desc=str(body.get("desc", old.get("desc", "")))[:300], project=project, recipe=recipe,
             saved=time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()))
    json.dump(d, open(os.path.join(SHOTS, name + ".json"), "w"), indent=1)
    return d


# ---------------------------------------------------------------- library: projects, sets, characters, props

@app.get("/library")
def library_all(project: str = ""):
    """Everything saved, by kind. With ?project=, that project's items plus shared ones (no project)."""
    out = {k: [dict(name=i["name"], desc=i.get("desc", ""), project=i.get("project"), saved=i.get("saved"), data=i.get("data"))
               for i in assets.list_items(k, project or None)] for k in assets.KINDS if k != "projects"}
    shots = shots_list(project)
    out["projects"] = [dict(name=i["name"], desc=i.get("desc", ""), saved=i.get("saved"), data=i.get("data"),
                            shots=sum(1 for x in shots_list(i["name"])))
                       for i in assets.list_items("projects")]
    out["shots"] = shots
    return out


@app.get("/library/{kind}/{name}")
def library_get(kind: str, name: str):
    try:
        it = assets.get(kind, name)
    except assets.AssetError as e:
        raise HTTPException(400, str(e))
    if it is None:
        raise HTTPException(404, f"no {kind[:-1]} named '{name}'")
    return it


@app.post("/library/{kind}/save")
def library_save(kind: str, body: dict):
    """Save a set, character, prop or project: {"name", "desc"?, "project"?, "data": {...}} (see previz/assets.py)."""
    try:
        return assets.save(kind, body.get("name"), body.get("data", {}), body.get("desc", ""), body.get("project"))
    except assets.AssetError as e:
        raise HTTPException(400, str(e))


@app.post("/library/{kind}/{name}/archive")
def library_archive(kind: str, name: str):
    """Move a saved item out of the library (kept in assets/_archive, not deleted)."""
    try:
        return assets.archive(kind, name)
    except assets.AssetError as e:
        raise HTTPException(400, str(e))


def _notes(shot):
    p = os.path.join(NOTES, shot + ".json")
    if not os.path.exists(p):
        return []
    try:
        return json.load(open(p))
    except Exception:
        return []


@app.get("/notes/{shot}")
def notes_get(shot: str):
    return _notes(_shot_name(shot))


@app.post("/notes/{shot}")
def notes_add(shot: str, body: dict):
    shot = _shot_name(shot)
    text = str(body.get("text", "")).strip()[:1000]
    if not text:
        raise HTTPException(400, "a note needs text")
    fps = int(body.get("fps", 24))
    frame = int(body["frame"]) if body.get("frame") is not None else int(round(float(body.get("t", 0)) * fps))
    with _notes_lock:
        ns = _notes(shot)
        if len(ns) >= 500:
            raise HTTPException(400, "500 notes on this shot already")
        n = dict(id=uuid.uuid4().hex[:8], frame=frame, t=round(frame / fps, 3), actor=body.get("actor"),
                 text=text, by=str(body.get("by", "director"))[:40], on=str(body.get("on", "scene"))[:20],
                 created=time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()), resolved=False)
        ns.append(n)
        ns.sort(key=lambda x: x["frame"])
        json.dump(ns, open(os.path.join(NOTES, shot + ".json"), "w"), indent=1)
    return n


@app.post("/notes/{shot}/resolve")
def notes_resolve(shot: str, body: dict):
    shot = _shot_name(shot)
    with _notes_lock:
        ns = _notes(shot)
        for n in ns:
            if n["id"] == body.get("id"):
                n["resolved"] = bool(body.get("resolved", True))
                if body.get("reply"):
                    n["reply"] = str(body["reply"])[:1000]
                json.dump(ns, open(os.path.join(NOTES, shot + ".json"), "w"), indent=1)
                return n
    raise HTTPException(404, "no such note")
