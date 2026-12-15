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
| `PREVIZ_KEEP_DAYS` | `7` | Delete jobs older than this |
| `PREVIZ_ALLOW_PUBLIC` | `0` | Set to 1 to accept non-private callers (not advised) |

Motion data: CMU Graphics Lab Motion Capture Database (mocap.cs.cmu.edu), via the
`meshula/cmu-mocap` mirror.
