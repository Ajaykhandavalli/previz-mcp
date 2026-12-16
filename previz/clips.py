"""Stage 2: turn a rendered guide video into a final video on WaveSpeed.

The person uploads reference images in Previz Studio. This service stores them with the clip's settings and
prompts; the n8n workflow "Previz - Make video" (which holds the WaveSpeed key) does the paid calls:
  1. Studio POST /clips/start {job, images: [{name, data: base64}], start, look, photo_prompt?, video_prompt?,
     duration?, resolution?}  -> {clip, estimate_usd}. The n8n proxy then starts the workflow with the clip id.
  2. n8n GET /clips/{clip}/spec, uploads the images, room.png and depth.mp4 to WaveSpeed, makes the start photo
     (Seedream 5.5 Edit: your images + the grey set layout) unless you chose your own first image, then MiniMax
     H3 Lite reference-to-video with ONLY the start photo + the depth video (extra face photos get flagged).
  2b. If the person left "the director AI writes the prompts" on, n8n asks POST /clips/{clip}/prompt_request {urls}
     for a chat request (same service and model as the Studio director; it sees your images, the set layout, 16 frames
     of the guide and, on WaveSpeed, the guide video), sends it with its stored key, and hands the answer to
     POST /clips/{clip}/prompt_answer {completion}. Up to 3 tries (with video, images only, text only), then the
     filled-in prompts are used, so a bad answer never stops the video.
  3. n8n POST /clips/{clip}/status {stage | status, error} along the way and POST /clips/{clip}/file?name=...
     with the finished MP4 (and the start photo). Studio polls GET /clips/{clip} and offers the download.
"""
import base64
import json
import os
import re
import time
import uuid

from . import director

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
    ai = body.get("ai")
    if isinstance(ai, dict) and ai.get("on", True):
        prov = ai.get("provider") if ai.get("provider") in director.PROVIDERS else director.PROVIDER
        model = str(ai.get("model") or "").strip() or director.PROVIDERS[prov]["model"]
        if not director.MODEL_OK.match(model):
            raise ClipError("the AI model id looks wrong (for example minimax/minimax-m4)")
        st["ai"] = {"provider": prov, "model": model, "attempt": 0}
        st["direction"] = [str(x)[:800] for x in (body.get("direction") or []) if str(x).strip()][-12:]
        st["draft_photo_prompt"], st["draft_video_prompt"] = st["photo_prompt"], st["video_prompt"]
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
    out = {k: st[k] for k in keys}
    out["ai"] = bool(st.get("ai"))
    out["sheet"] = os.path.exists(os.path.join(jobs, st["job"], "sheet.jpg"))
    out["clay"] = os.path.exists(os.path.join(jobs, st["job"], "clay.mp4"))          # lit clay guide: the prompt AI watches it
    out["room_clay"] = os.path.exists(os.path.join(jobs, st["job"], "room_clay.png"))
    return out


# ---------------------------------------------------------------- the director AI writes the two prompts
PROMPT_RULES = """You write the two generation prompts that turn a grey-box previz shot into the final video.
The director planned the shot with you in Previz Studio; now you see the people's reference images, the grey
layout of the set, frames of the rendered guide video and, if attached, the guide video itself.

Step 1, START PHOTO: Seedream 5.5 Edit gets these images in this order: the person's reference images
(image 1 .. image N), then the grey 3D layout of the set seen from the shot camera at the first frame (the last
image). Write photo_prompt: name each image by its number and say what to take from it (who it is, face, hair,
skin tone, body, clothes, or the place). Keep the layout, object positions and camera angle of the last image,
but make it a real photograph. Put each person where the guide shows them at the first frame, in that pose and
facing that way. Add place, light, colour and mood from the look notes and the direction. Full detail, photoreal.

Step 2, VIDEO: MiniMax H3 Lite gets ONLY the start photo (as its reference image) and the guide's depth video
(as its reference video, grey depth only, no faces). Write video_prompt: what happens over time with seconds
("0-2 s: ...", "2-5 s: ..."), every body action and gesture, facial expression, the camera move, and the
mood. Say it must follow the motion and camera of the reference video exactly and keep the same people, faces
and clothes as the reference image. Natural human motion and weight, real physics.

Use the director's own words and intent. Each prompt at most 1,500 characters, plain English, no lists of
tags. If the start mode is "first", the person's first image is already the start photo: still write
photo_prompt (it is kept for the record) and make video_prompt match that image.
Answer with JSON only: {"photo_prompt": "...", "video_prompt": "...", "say": "one short sentence for the director"}"""


def _shot_text(jobs, st):
    jd = os.path.join(jobs, st["job"])
    try:
        rep = json.load(open(os.path.join(jd, "report.json")))
    except Exception:
        rep = {}
    try:
        recipe = json.load(open(os.path.join(jd, "recipe.json")))
    except Exception:
        recipe = {}
    info = {"length_seconds": st["duration"], "aspect": st["aspect"], "start_mode": st["start"],
            "number_of_reference_images": len(st["refs"]), "look_notes": st.get("look") or "",
            "director_instructions_in_order": st.get("direction") or [],
            "guide_description": rep.get("video_prompt") or "",
            "draft_photo_prompt": st.get("draft_photo_prompt") or st["photo_prompt"],
            "draft_video_prompt": st.get("draft_video_prompt") or st["video_prompt"]}
    rt = json.dumps(recipe)
    return json.dumps(info, indent=1) + "\n\nShot recipe (the plan the guide video was rendered from):\n" + rt[:14000]


def prompt_request(jobs, clip, body):
    """Next chat request for the prompt writer, or {"skip": true} when there is nothing (more) to ask."""
    d = _dir(jobs, clip)
    st = _read(d)
    ai = st.get("ai")
    if not ai or st.get("prompts_done") or ai.get("attempt", 0) >= 3:
        return {"skip": True, "attempt": (ai or {}).get("attempt", 0)}
    ai["attempt"] = n = ai.get("attempt", 0) + 1
    urls = body.get("urls") or {}
    ok = lambda u: isinstance(u, str) and u.startswith("https://")
    parts = [{"type": "text", "text": _shot_text(jobs, st)}]
    clay = os.path.exists(os.path.join(jobs, st["job"], "clay.mp4"))
    if n < 3:   # try 3 is text only
        for i, u in enumerate([u for u in (urls.get("ref") or []) if ok(u)][:8]):
            parts += [{"type": "text", "text": f"Image {i + 1} (reference from the person):"},
                      {"type": "image_url", "image_url": {"url": u}}]
        if ok(urls.get("room")):
            parts += [{"type": "text", "text": "Last image for Seedream: the grey 3D layout of the set at the first frame, from the shot camera:"},
                      {"type": "image_url", "image_url": {"url": urls["room"]}}]
        if ok(urls.get("sheet")):
            parts += [{"type": "text", "text": "16 frames of the guide video in time order (top row left to right, then bottom row): " +
                                               ("a lit grey clay render with real body shapes, light and shadow:" if clay else
                                                "grey depth with a coloured pose skeleton on each person:")},
                      {"type": "image_url", "image_url": {"url": urls["sheet"]}}]
        if n == 1 and ai["provider"] == "wavespeed" and "minimax" in ai["model"] and ok(urls.get("clay")):
            parts += [{"type": "text", "text": "The guide video as a lit grey clay render (same camera, bodies and motion as the "
                                               "depth video that goes to H3 Lite):"},
                      {"type": "video_url", "video_url": {"url": urls["clay"]}}]
        elif n == 1 and ai["provider"] == "wavespeed" and "minimax" in ai["model"] and ok(urls.get("video")):
            parts += [{"type": "text", "text": "The guide depth video itself (this exact video goes to H3 Lite):"},
                      {"type": "video_url", "video_url": {"url": urls["video"]}}]
    else:
        parts[0]["text"] += "\n\n(The images could not be shown to you; write from the plan above.)"
    req = {"model": ai["model"], "temperature": 0.4, "response_format": {"type": "json_object"},
           "messages": [{"role": "system", "content": PROMPT_RULES}, {"role": "user", "content": parts}]}
    if ai["provider"] == "openrouter":
        req["reasoning"] = {"effort": director.EFFORT}
    else:
        req["reasoning_effort"] = director.EFFORT
    st["stage"] = f"the director AI ({ai['model']}) is writing the prompts" + (f" (try {n})" if n > 1 else "")
    st["status"] = "making"
    st["updated"] = time.time()
    _save(d, st)
    return {"skip": False, "attempt": n, "provider": ai["provider"], "request": req}


def prompt_answer(jobs, clip, body):
    """Read the prompt writer's answer. done=true when the prompts are final (written, or out of tries)."""
    d = _dir(jobs, clip)
    st = _read(d)
    ai = st.get("ai") or {}
    err = None
    if st.get("prompts_done"):
        return {"done": True, "ok": True, "error": None, "photo_prompt": st["photo_prompt"], "video_prompt": st["video_prompt"]}
    try:
        comp = body.get("completion") or {}
        if isinstance(comp, str):
            comp = json.loads(comp)
        if comp.get("error"):
            e = comp["error"]
            raise ValueError((e.get("message") if isinstance(e, dict) else str(e))[:300])
        out = director._json_from(comp["choices"][0]["message"]["content"])
        pp, vp = str(out.get("photo_prompt") or "").strip(), str(out.get("video_prompt") or "").strip()
        if len(pp) < 40 or len(vp) < 40:
            raise ValueError("the answer had no usable prompts")
        st.update(photo_prompt=pp[:3000], video_prompt=vp[:3000], prompts_done=True,
                  prompts_by=comp.get("model") or ai.get("model"), ai_say=str(out.get("say") or "")[:600])
    except Exception as e:
        err = str(e)[:300] or "no answer"
        st.setdefault("ai_errors", []).append(f"try {ai.get('attempt')}: {err}")
    done = bool(st.get("prompts_done")) or ai.get("attempt", 0) >= 3
    if done and not st.get("prompts_done"):
        st["prompts_by"] = "filled-in prompts (the AI could not answer)"
    st["updated"] = time.time()
    _save(d, st)
    return {"done": done, "ok": err is None, "error": err, "photo_prompt": st["photo_prompt"], "video_prompt": st["video_prompt"]}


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
