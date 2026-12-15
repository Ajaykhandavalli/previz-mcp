# Shot recipe guide (previz)

A recipe is JSON describing one shot. The server builds a grey-box Blender scene from it,
checks it, and renders guide videos (depth + pose) for video models such as MiniMax H3 Lite,
Wan or Kling. Workflow: `list_sets` / `search_moves` -> write recipe -> `plan_shot` (free, ~20 s,
returns problems) -> fix -> `render_shot` (~1.5 min) -> `get_shot` for links.

## Coordinates
Metres. x = right, y = away from the default camera (the default camera sits at -y looking +y),
z = up. Actors stand on the floor at `mark: [x, y]`.
Facing angles (`face` in degrees): 0 = facing -y (toward a camera in front), 90 = facing +x,
-90 = facing -x, 180 = facing away (+y). Prefer bodies turned partly to camera; a full back
view makes image models draw a faceless mannequin.

## Top level
```json
{"duration": 8, "fps": 24, "size": "720x1280", "far": 16,
 "set": "milan" | {"name": "milan", "remove": ["umb_1", "lamp_*"], "add": [...]},
 "fx": [...], "actors": [...], "camera": {...}, "room_t": 2.9}
```
- duration 2-15 s. fps 16, 24 or 30 (H3 Lite needs 24+). size 720x1280 (9:16) default; also 1280x720, 720x720, 576x1024, 1024x576, 768x1344, 1344x768.
- far: metres that map to black in the depth video (12-20 for streets, 6-8 for rooms).
- room_t: time of the "room" still (set without people) for making a matching start photo. Default: first moment the camera is fully on an actor.

## set
`name`: one of list_sets. `remove`: object names (or prefix with `*`). `add`: extra props:
`{"type": "box", "name": "crate", "at": [x, y, z_centre], "size": [sx, sy, sz], "rot": deg}` or
`{"type": "cylinder", "at": [x, y, z_centre], "r": 0.3, "h": 1.0}`.

## actors
```json
{"name": "maya", "height": 1.70, "mark": [0, 0],
 "moves": [{"move": "scared_look", "face": 115},
           {"move": "walk_to_run", "at": 5.5, "face": 0, "turn": 0.6}]}
```
- moves play one after another; each starts at `at` seconds (first at 0) and cross-fades 0.3 s.
- `face`: degrees, "camera", another actor's name, an fx name, or [x, y]. Travelling moves
  (walks, runs) go in the facing direction. Omit to keep the previous facing.
- `turn`: seconds to turn into the new facing before the move starts (default 0.6).
- optional: `skip` (seconds into the move), `duration`, `mirror` (true), `travel` (0-1 scale of
  how far the move travels; in-place moves default 0.25).
- A move shorter than the gap holds its last pose. Keep actors at least 0.6 m apart.

## fx
`{"type": "explosion", "name": "blast", "at": [x, y], "t": 0.5, "size": 1.0, "car": true, "shake": true}`
A car is thrown up, fireballs, smoke column, debris; the camera shakes. Keep it 10 m+ from the
camera at size 1, or it fills the frame.

## camera
Keyframed (best for designed shots):
```json
{"lens": 32, "handheld": 0.004,
 "keys": [{"t": 0, "pos": [2.2, -5, 1.55], "look": "blast"},
          {"t": 2.0, "look": "blast"},
          {"t": 2.9, "pos": [2.45, -5, 1.5], "look": "group"}],
 "follow": {"target": "group", "from": 5.5, "distance": 5.2, "center": 0.6}}
```
- Each key may set `pos` [x, y, z] and/or `look`. Positions and looks ease between keys.
  A look change between two close keys (0.5-1 s) is a whip-pan.
- look: [x, y, z], an actor name (aims at the chest), "group" (all actors), or an fx name.
- follow: from time `from`, the camera stays `distance` m ahead of the target along the way it
  moves (a dolly back in front of runners) and eases sideways toward it (`center` 0-1).
- lens: 24-28 wide, 32-35 normal, 50+ tight. 9:16 with 32 mm sees only about 24 degrees across,
  so for a reveal the subject must start more than ~15 degrees off the opening aim.
Or a preset around one actor: `{"preset": "push_in" | "orbit" | "push_orbit" | "static" | "track_back" | "pan_reveal_orbit" | "kata_drift", "target": "maya", "lens": 42}`.

## Checks returned by plan_shot / render_shot
CAMERA_INSIDE, HIDDEN (subject behind an object while the camera looks at it), OUT_OF_FRAME,
TOO_CLOSE (object within 0.6 m of the lens), OVERLAP (actors < 0.45 m apart), JUMP (bad move
join), FX_FILLS_FRAME, NO_REVEAL (a pan target was already in frame). `ok` is false when any of
the first six appear. Fix and plan again before rendering.

## Using the output with H3 Lite (WaveSpeed)
depth.mp4 = reference video. room.png = layout for the start photo (Seedream edit with character
refs + room.png). Send H3 Lite only ONE start photo plus depth.mp4; extra face photos get flagged.
Prompt: "Follow the camera move and body motion of the reference video exactly ... The reference
video is a grey layout guide only; render a real, photorealistic video."
