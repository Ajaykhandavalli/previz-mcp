# previz-mcp

A small service that turns a JSON **shot recipe** into a grey-box Blender guide video
(depth, pose, combo and a preview), with automatic camera checks. It is meant to be
driven by an LLM through MCP (Grok, Claude, others) and its depth video fed to a
video model such as MiniMax H3 Lite reference-to-video.

- Engine: Blender as a Python module (`bpy` 5.3.1), CMU motion capture (free for commercial use).
- API: FastAPI on port 8790, private network only by default.
- Recipe guide for LLMs: [`previz/RECIPE.md`](previz/RECIPE.md). Examples in [`examples/`](examples/).

## Run

```bash
docker compose up -d --build
curl http://127.0.0.1:8790/health
```

## API

| Method | Path | What it does |
| --- | --- | --- |
| GET | `/guide` | The recipe guide (markdown) |
| GET | `/sets` | Sets, their marks and objects |
| GET | `/moves?q=run&limit=10` | Search the motion library (built-in and saved custom moves) |
| GET | `/poses` | Custom-motion building blocks: controls, poses, gestures, hand shapes, anchors |
| POST | `/preview_move` | Stick-figure sheet, GIF and text report of one move with layers (about 1 s) |
| POST | `/moves/save` | Save a custom move (base move + layers) under a name |
| POST | `/plan` | Check a recipe in about 3 s (no video). Returns issues to fix |
| POST | `/render` | Queue a render. Returns a job id |
| GET | `/jobs/{id}` | Job status, files and links |
| GET | `/files/{id}/{name}` | Download an output file |
| GET | `/studio` | Previz Studio, the director UI (3D viewer, timeline, scene and pose editors, notes) |
| POST | `/scene_data` | Per-frame scene for the studio viewer (set meshes, camera, every joint), about 3 s |
| POST | `/pose_frames` | Joint positions of one move with layers, for the studio's live pose preview |
| GET | `/moves/{name}` | One move's definition (custom moves include base and layers) |
| GET | `/shots`, `/shots/{name}` | Saved shots (name + recipe; the single shot includes its notes) |
| POST | `/shots/save` | Save a shot: `{"name", "recipe", "desc"?}` |
| GET/POST | `/notes/{shot}` | Frame-exact notes: `{"frame", "fps"?, "text", "actor"?, "by"?, "on"?}` |
| GET | `/library?project=` | Saved projects, sets, characters, props (and shots), filtered to a project plus shared items |
| GET | `/library/{kind}/{name}` | One saved item |
| POST | `/library/{kind}/save` | Save a set, character, prop or project: `{"name", "desc"?, "project"?, "data"}` |
| POST | `/library/{kind}/{name}/archive` | Move an item out of the library (kept under `assets/_archive`) |
| POST | `/notes/{shot}/resolve` | Mark a note done: `{"id", "resolved"?, "reply"?}` |
| POST | `/director/prompt` | Build the LLM request for a director instruction: `{"instruction", "recipe", "actor"?, "t"?, "history"?, "problems"?, "project"?}` |
| POST | `/director/parse` | Read the LLM answer: `{"completion"}` -> `{"say", "recipe", "problems"}` |
| POST | `/director/ask` | Local tests only (`PREVIZ_DIRECTOR_TEST_URL`); on the VPS the n8n proxy answers this path |

## Previz Studio (director UI)

`/studio` is one page that lets a person take over a shot:

- **Viewer**: free 3D view or the shot camera, with a timeline that shows frame and second, move starts, pose keys and notes.
- **Scene tab**: set, length, frame, camera preset and lens, people (mark, height, moves with start time and facing, props).
- **Drag to animate**: in the Pose tab, drag the balls on the hands and feet at any frame; a key is made there, the limb's starting position is pinned at the previous key, and the frames in between fill in on a smooth curve. Onion skin shows the keys before and after.
- **Director tab**: type what should happen by second ("from 1 s to 4 s she waves, then walks to the window"). MiniMax M4 on WaveSpeed (default) or Grok on OpenRouter, called by the n8n proxy so the keys stay in n8n, rewrites the recipe; the Studio runs the scene check, sends any problems back for one automatic fix, applies the change and keeps an undo list. The Model box takes any model id the chosen service offers (empty = default). The director has no content filter of its own; the AI service's own rules apply.
- **Prop and set catalog** (`previz/catalog.py`): about 1,100 parametric grey-box props and 414 ready sets (69 places x 6 variants). The director picks sets and props from plain words ("put her in a cafe, add a piano"); Studio Library has a catalog search with Add/Use buttons; MCP tools search_props / search_sets.
- **Whole-body motion**: the `root` control (lift, slide, spin, tip forward/back/sideways, pivot height), gestures jump, hop, spin, fall_back, fall_forward, stumble, lie_down, get_up, kneel_down, sit_down_floor, cartwheel, backflip, lying/kneeling/sitting/airborne poses, and `"reverse": true` on any move (backward walk). Pose tab has Whole body sliders; the Scene tab has a "back" box per move.
- **Pose tab**: add keys at the playhead, poses and gestures, and slider controls for torso, head, hips, shoulders, arms, hands and legs. A live ghost shows the change at once; the full scene refreshes after a moment. Save the result as a reusable move or a single pose.
- **Library tab and project picker**: save the selected person as a character, make props, build a set (untick pieces, add boxes and cylinders) and save it, then reuse any of them in other shots. A project groups shots and items.
- **Notes tab**: notes pinned to an exact frame and second. Notes are stored with the shot, and an LLM reads them with the shot (`GET /shots/{name}`), fixes the recipe and marks them done with a reply.
- **Recipe tab**: the raw recipe JSON and the auto-written video prompt.
- **Render guide video**: renders and plays the result with frame stepping, and lets you add a note at the frame on screen.

On the VPS it is reached through an n8n webhook proxy (one secret URL; `?p=<path>` for GET, `{"path","body"}` POST for the rest). three.js r170 is vendored under `previz/static` (MIT, see `LICENSE-three.txt`).

## CLI

```bash
python -m previz run examples/milan_explosion.json --out out --mode plan
python -m previz run examples/milan_explosion.json --out out --mode render
python -m previz moves karate
```

## Settings

| Env | Default | Meaning |
| --- | --- | --- |
| `PREVIZ_DATA` | `/data` | Jobs folder |
| `PREVIZ_MOCAP` | `/opt/cmu-mocap/data` | CMU BVH files |
| `PREVIZ_PUBLIC_BASE` | (none) | Base URL used to build download links |
| `PREVIZ_DIRECTOR_PROVIDER` | `wavespeed` | Default director AI: `wavespeed` (MiniMax M4 on WaveSpeed LLM) or `openrouter` (Grok) |
| `PREVIZ_DIRECTOR_WAVESPEED_MODEL` | `minimax/minimax-m4` | WaveSpeed LLM model id |
| `PREVIZ_DIRECTOR_MODEL` | `x-ai/grok-4.7` | OpenRouter model id |
| `PREVIZ_DIRECTOR_TEST_URL` | (none) | Local tests: an OpenAI-style chat URL that `/director/ask` calls directly |
| `PREVIZ_KEEP_DAYS` | `7` | Delete jobs older than this |
| `PREVIZ_ALLOW_PUBLIC` | `0` | Set to 1 to accept non-private callers (not advised) |

Motion data: CMU Graphics Lab Motion Capture Database (mocap.cs.cmu.edu), via the
`meshula/cmu-mocap` mirror.
