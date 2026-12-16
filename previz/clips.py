"""Stage 2: turn a rendered guide video into a final video on WaveSpeed.

The person uploads reference images in Previz Studio. This service stores them with the clip's settings and
prompts; the n8n workflow "Previz - Make video" (which holds the WaveSpeed key) does the paid calls:
  1. Studio POST /clips/start {job, images: [{name, data: base64}], start, look, photo_prompt?, video_prompt?,
     duration?, resolution?}  -> {clip, estimate_usd}. The n8n proxy then starts the workflow with the clip id.
  2. n8n GET /clips/{clip}/spec, uploads the images, room.png and depth.mp4 to WaveSpeed, makes the start photo
     (Seedream 5.5 Edit: your images + the grey set layout) unless you chose your own first image, then MiniMax
     H3 Lite reference-to-video with ONLY the start photo + the depth video (extra face photos get flagged).
  3. n8n POST /clips/{clip}/status {stage | status, error} along the way and POST /clips/{clip}/file?name=...
     with the finished MP4 (and the start photo). Studio polls GET /clips/{clip} and offers the download.
"""
import base64
import json
import os
import re
import time
import uuid

MAX_IMAGES = 8                    # Seedream edit takes 10 images: up to 8 of yours + the set layout
MAX_IMAGE_BYTES = 6 * 1024 * 1024
SAVE_NAMES = {"final.mp4", "start_photo.jpg"}
RATE = {"768p": 0.09, "480p": 0.05}   # USD per second of video incl. the reference video (measured ~0.09 at 768p)
PHOTO_USD = 0.04
STALE_S = 40 * 60                 # no word from n8n for this long -> failed
ASPECT = {"720x1280": "9:16", "768x1344": "9:16", "576x1024": "9:16", "1280x720": "16:9", "1344x768": "16:9",
          "1024x576": "16:9", "720x720": "1:1"}


class ClipError(ValueError):
    pass


def _dir(jobs, clip):
    if not re.fullmatch(r"clip[0-9a-f]{12}", clip or ""):
        raise ClipError("no such video")
    d = os.path.join(jobs, clip)
    if not os.path.isdir(d):
        raise ClipError("no such video (videos are kept 7 days)")
    return d


def _read(d):
    return json.load(open(os.path.join(d, "status.json")))


def _save(d, st):
    tmp = os.path.join(d, "status.tmp")
    json.dump(st, open(tmp, "w"), indent=1)
    os.replace(tmp, os.path.join(d, "status.json"))


def _job_info(jobs, job):
    if not job or not str(job).isalnum() or str(job).startswith("clip"):
        raise ClipError("render the guide video first (no guide job given)")
    jd = os.path.join(jobs, job)
    try:
        st = json.load(open(os.path.join(jd, "status.json")))
    except Exception:
        raise ClipError("that guide render no longer exists (renders are kept 7 days); render it again")
    if st.get("status") != "done":
        raise ClipError("the guide render is not finished yet")
    for f in ("depth.mp4", "room.png"):
        if not os.path.exists(os.path.join(jd, f)):
            raise ClipError(f"the guide render's {f} was cleaned up (files are kept 48 h); render the shot again")
    try:
        recipe = json.load(open(os.path.join(jd, "recipe.json")))
    except Exception:
        recipe = {}
    return st, recipe


def default_prompts(jobs, job, look="", n_images=1, start="seedream"):
    st, recipe = _job_info(jobs, job)
    rep = st.get("report") or {}
    names = [a.get("character") or a.get("name") for a in recipe.get("actors", []) if isinstance(a, dict)]
    who = ", ".join(n for n in names if n) or "the person"
    look = (look or "").strip()
    photo = (f"The first {n_images} reference image{'s show' if n_images > 1 else ' shows'} the people and how they look: "
             f"keep their faces, hair, skin tone and clothes exactly. The last reference image is only a grey 3D layout "
             f"of the scene: copy its layout, objects and camera angle exactly, but make everything a real photograph. "
             f"Show {who} in the scene where the action starts, full body, bodies turned toward the camera. "
             + (look + ". " if look else "") +
             "Photorealistic, natural skin texture, cinematic film still.")
    video = (rep.get("video_prompt") or "Follow the camera move and body motion of the reference video exactly.")
    video += " Same faces, hair and clothes as the reference image." + (" " + look + "." if look else "")
    return {"photo_prompt": photo, "video_prompt": video, "duration": _dur(rep, recipe),
            "aspect": ASPECT.get(str(recipe.get("size", "720x1280")), "9:16"), "fps": int(recipe.get("fps", 24)),
            "start": start}


def _dur(rep, recipe):
    d = rep.get("duration") or recipe.get("duration") or 8
    return int(max(4, min(15, round(float(d)))))


def estimate(duration, resolution, start):
    return round(duration * RATE.get(resolution, 0.09) + (PHOTO_USD if start == "seedream" else 0), 2)


def start(jobs, body):
    job = str(body.get("job") or "")
    _, recipe = _job_info(jobs, job)
    if int(recipe.get("fps", 24)) < 24:
        raise ClipError("H3 Lite needs a guide video at 24 fps or more: set the shot to 24 fps and render again")
    imgs = body.get("images") or []
    if not isinstance(imgs, list) or not imgs:
        raise ClipError("add at least one reference image")
    if len(imgs) > MAX_IMAGES:
        raise ClipError(f"use at most {MAX_IMAGES} reference images")
    mode = body.get("start") if body.get("start") in ("seedream", "first") else "seedream"
    res = body.get("resolution") if body.get("resolution") in RATE else "768p"
    base = default_prompts(jobs, job, body.get("look", ""), len(imgs), mode)
    dur = int(body.get("duration") or base["duration"])
    if not 4 <= dur <= 15:
        raise ClipError("length must be 4 to 15 seconds")
    clip = "clip" + uuid.uuid4().hex[:12]
    d = os.path.join(jobs, clip)
    os.makedirs(d)
    refs = []
    try:
        for i, im in enumerate(imgs):
            raw = str((im or {}).get("data", "")) if isinstance(im, dict) else str(im)
            raw = raw.split(",", 1)[1] if raw.startswith("data:") else raw
            b = base64.b64decode(raw, validate=False)
            if not b or len(b) > MAX_IMAGE_BYTES:
                raise ClipError(f"image {i + 1} is empty or larger than 6 MB")
            kind = "png" if b[:8] == b"\x89PNG\r\n\x1a\n" else ("jpg" if b[:3] == b"\xff\xd8\xff" else
                                                                 ("webp" if b[8:12] == b"WEBP" else None))
            if not kind:
                raise ClipError(f"image {i + 1} is not a JPEG, PNG or WebP picture")
            name = f"ref_{i + 1}.{kind}"
            open(os.path.join(d, name), "wb").write(b)
            refs.append(name)
    except ClipError:
        import shutil
        shutil.rmtree(d, ignore_errors=True)
        raise
    st = {"clip": clip, "job": job, "status": "queued", "stage": "starting", "created": time.time(), "updated": time.time(),
          "refs": refs, "start": mode, "resolution": res, "duration": dur, "aspect": base["aspect"],
          "photo_prompt": str(body.get("photo_prompt") or base["photo_prompt"])[:3000],
          "video_prompt": str(body.get("video_prompt") or base["video_prompt"])[:3000],
          "look": str(body.get("look") or "")[:600], "shot": str(body.get("shot") or "")[:60],
          "estimate_usd": estimate(dur, res, mode)}
    _save(d, st)
    return {"clip": clip, "estimate_usd": st["estimate_usd"], "status": "queued"}


def get(jobs, clip):
    d = _dir(jobs, clip)
    st = _read(d)
    if st.get("status") in ("queued", "making") and time.time() - float(st.get("updated", 0)) > STALE_S:
        st.update(status="failed", error="no progress from the video service for 40 minutes; check WaveSpeed or try again")
        _save(d, st)
    st["files"] = [f for f in sorted(SAVE_NAMES) if os.path.exists(os.path.join(d, f))]
    return st


def spec(jobs, clip):
    """What the n8n workflow needs to make the video."""
    st = get(jobs, clip)
    keys = ("clip", "job", "refs", "start", "resolution", "duration", "aspect", "photo_prompt", "video_prompt", "estimate_usd")
    return {k: st[k] for k in keys}


def status(jobs, clip, body):
    d = _dir(jobs, clip)
    st = _read(d)
    if st.get("status") in ("done", "failed") and body.get("status") not in ("done", "failed"):
        return st
    for k in ("stage", "error", "photo_url", "video_url", "cost_usd", "balance_before", "balance_after"):
        if body.get(k) is not None:
            st[k] = body[k] if not isinstance(body[k], str) else body[k][:1500]
    if body.get("status") in ("making", "done", "failed"):
        st["status"] = body["status"]
        if body["status"] in ("done", "failed"):
            st["finished"] = time.time()
    elif st.get("status") == "queued":
        st["status"] = "making"
    if st.get("status") == "done" and not os.path.exists(os.path.join(d, "final.mp4")):
        st.update(status="failed", error=st.get("error") or "the finished video did not arrive")
    st["updated"] = time.time()
    _save(d, st)
    return st


def save_file(jobs, clip, name, data):
    d = _dir(jobs, clip)
    if name not in SAVE_NAMES:
        raise ClipError("file name must be final.mp4 or start_photo.jpg")
    if not data or len(data) < 1000:
        raise ClipError("the file is empty")
    p = os.path.join(d, name)
    open(p + ".part", "wb").write(data)
    os.replace(p + ".part", p)
    st = _read(d)
    st["updated"] = time.time()
    _save(d, st)
    return {"saved": name, "bytes": len(data)}


def list_clips(jobs, job=None, limit=20):
    out = []
    for c in os.listdir(jobs):
        if not c.startswith("clip"):
            continue
        try:
            st = _read(os.path.join(jobs, c))
        except Exception:
            continue
        if job and st.get("job") != job:
            continue
        out.append({k: st.get(k) for k in ("clip", "job", "shot", "status", "stage", "created", "duration", "resolution",
                                           "estimate_usd", "cost_usd", "error")})
    out.sort(key=lambda x: -(x.get("created") or 0))
    return out[:limit]
