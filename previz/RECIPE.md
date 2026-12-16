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
`name`: a built-in set (list_sets), a catalog set (`search_sets`: about 400 rooms and places, e.g. living_room,
kitchen, cafe, office, gym, city_street, park, beach, rooftop, subway_platform; each also as _small, _large, _busy,
_minimal, _flipped) or a saved set. `remove`: object names (or prefix with `*`). `add`: extra pieces:
- a catalog prop (`search_props`: about 1,100 grey-box props: furniture, kitchen, bathroom, office, tech, vehicles,
  street, nature, sport, music, buildings, structures): `{"type": "sofa_3seat", "name": "sofa", "at": [x, y], "rot": deg}`.
  `at` is the floor point under its centre; add a third value to stand it on something (`[x, y, 0.75]` on a desk top).
  At rot 0 its front faces the camera (-y); 180 faces away. Its `size` [width, depth, height] comes with the search.
- a plain shape: `{"type": "box", "name": "crate", "at": [x, y, z_centre], "size": [sx, sy, sz], "rot": deg}` or
  `{"type": "cylinder", "at": [x, y, z_centre], "r": 0.3, "h": 1.0}`.
A catalog set lists its objects and marks with `search_sets` (or GET /catalog/set?name=cafe).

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
- `props`: up to 4 things held in a hand, e.g. `"props": [{"type": "phone", "hand": "r"}, {"type": "cup",
  "hand": "l", "from": 0, "to": 4}]`. Types: phone, book, cup, bottle, bag (hangs from the hand), box (with
  `"size": [across, along, thick]` m). Shown only between `from` and `to`. Pair with a hand pose (phone_to_ear_r,
  hand shape cup) so the hand looks like it holds it. Video models follow props in the depth guide well.
- Custom poses and gestures: see "Custom motion" below.
- A move shorter than the gap holds its last pose. People can stand as close as real people do: about 1 m to talk,
  0.5-0.7 m for a handshake, 0.25-0.35 m between hips (marks) for a hug, slow dance, kiss or grapple.
- Moves come from two libraries (search_moves finds both): CMU motion capture (real people, long takes) and
  250 Mesh2Motion clips (mesh2motion.org, CC0: walks, runs, fights, dances, sitting, climbing, swimming,
  weapons, reactions; real finger motion). Mesh2Motion cycles (walks, runs, idles) repeat smoothly when the
  move lasts longer than the clip; in-place walks and runs travel at the speed their feet show.
- `figure`: the low-poly body Studio shows for the actor (GET /figures lists them, e.g. "psx-female-09" woman,
  "psx-26-doctor", "psx-18-police"). It changes only the viewer; the guide videos keep the plain mannequin.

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

## Custom motion (when no mocap move fits)
Any move entry can carry `"layers"`: keyed pose controls on top of the motion capture. Start from
`stand` (relaxed standing, loops forever) for still poses and gestures, or layer on a walk.
`list_poses` returns every control, pose, gesture, hand shape and reach anchor with its limits.
```json
{"move": "stand", "face": "camera", "layers": [
  {"t": 0.6, "gesture": "wave_r"},
  {"t": 3.4, "pose": "hands_on_hips", "head": {"tilt": 8}},
  {"t": 5.0, "arm_r": {"to": "chin"}, "hand_r": {"shape": "fist"}, "head": {"nod": 10}},
  {"t": 6.5, "arm_r": {"side": 8}, "w": 0}]}
```
- `t` is seconds from the start of that move. Values ease from key to key and hold after the last
  key; before a control's first key the mocap plays and the control eases in over 0.5 s.
- Controls (all directions are hers). The body has a 3-part spine (pelvis, waist, chest), a neck,
  heels and toes, and 21 points per hand:
  - spine: `torso` {bend, side, turn} bends from the hips; `chest` {bend, side, turn} bends at the waist
    (slouch, arch, twist the upper body only); `neck` {nod, tilt, turn} (jut the head, crane); `head` {nod, tilt, turn}.
  - `hips` {down, forward, left, turn, tilt} (feet stay planted: crouch, sit, lunge; `turn` swings the pelvis,
    `tilt` + raises her left hip for a hip drop or sway).
  - `shoulders` {up, forward, up_l, up_r, forward_l, forward_r} (shrug, hunch, one shoulder up).
  - `arm_l`/`arm_r` by angles {side, front, elbow, twist} or by reach {"to": anchor, forward, up, left},
    both with `elbow_out` (deg: swings the elbow out/up around the shoulder-wrist line, hand stays put).
  - `leg_l`/`leg_r` {lift, forward, out, knee} (`knee` deg: + turns the knee out, - in).
  - `foot_l`/`foot_r` {point, turn, heel_up}: `point` + points the toes down (- flexes up), `turn` + toes out,
    `heel_up` (m) rises onto the ball of the foot.
  - `hand_l`/`hand_r` {shape, curl, bend, side, twist}: `curl` = 5 numbers thumb..pinky (0 straight,
    1 relaxed, 3.4 fist) instead of a shape; `bend` + flexes the wrist toward the palm, `side` + toward the
    thumb, `twist` + turns the palm up (supinate). Arms and legs also take
  `{"at": [forward, left, up]}`: put the wrist or ankle at that point, in metres from the floor under
  her pelvis (Previz Studio writes these when a person drags a hand or foot). Hand and foot positions
  follow a smooth curve through all their keys, and a foot moved along the floor lifts in a small step. `w` 0-1 blends the key's
  arm/leg/hand controls with the mocap; `w: 0` hands a limb back to the mocap.
- `pose` fills in a named pose; `gesture` inserts a timed macro (wave_r, nod_yes, shake_no,
  look_around, clap, shrug, and the whole-body ones below).
- Also per move: `speed` (0.25-4), `loop` (ping-pong the mocap instead of holding the last frame) and
  `reverse` (play the mocap backwards: a walk becomes a backward walk, still facing the same way).

### Whole-body motion (no mocap needed)
`root` {up, forward, left, turn, pitch, roll, pivot} moves and tips the whole body after everything else:
`up` lifts her off the floor (m), `forward`/`left` slide her (m), `turn` spins her to her left (deg, 360 = one
turn), `pitch` tips her about the floor point under her pelvis (+ forward, 90 = face down; - back),
`roll` tips her onto her left side (+), `pivot` raises the turning point (0.95 = her hips, for flips). Tipped
over, she rests on the floor surface by herself. A key that leaves a root value out counts it as 0, so repeat
root values on later keys to stay down.
- Gestures: `jump`, `hop`, `spin`, `fall_back`, `fall_forward`, `stumble`, `lie_down`, `get_up`,
  `kneel_down`, `sit_down_floor`, `cartwheel`, `backflip`.
- Poses: `lying_back`, `lying_front`, `lying_side`, `kneel`, `kneel_one`, `sit_floor`, `airborne`, `upside_down`.
- Falls and lie_down end lying down; add the matching pose key after them (e.g. `{"t": 5, "pose": "lying_back"}`)
  to stay down, and `get_up` to stand again.
```json
{"move": "casual_walk", "reverse": true, "face": "camera", "duration": 2.5},
{"move": "stand", "at": 2.5, "layers": [{"t": 0.2, "gesture": "jump"}, {"t": 1.8, "gesture": "spin"},
  {"t": 3.2, "gesture": "fall_back"}, {"t": 4.9, "pose": "lying_back"}]},
{"move": "stand", "at": 1, "layers": [{"t": 0, "root": {"up": 0}}, {"t": 1.5, "root": {"up": 1.2, "turn": 90}},
  {"t": 3, "root": {"up": 1.2, "turn": 90, "pitch": 70}}]}
```
(The last one: she floats up 1.2 m, turns, and tips forward into a flying pose.)
- Check it first with `preview_move` (stick figure sheet + GIF + a text report of where each hand
  is, in a second, no Blender). Then `save_move` {name, base, layers, desc, tags} makes it a named
  move that `search_moves` finds and any recipe can use; extra `layers` in a recipe still apply.

## Library: saved sets, characters, props and projects

Save a piece once, then use it by name in any recipe (`library_list` shows what exists, `library_save` adds one):
- **Set**: `"set": "milan_quiet"` uses a saved set (a built-in base set with its own removed pieces and added
  boxes/cylinders). `{"name": "milan_quiet", "remove": [...], "add": [...]}` adds more on top.
- **Character**: an actor `{"character": "maya", "mark": [0, 0], "moves": [...]}` takes the saved height,
  look (written into the video prompt, e.g. "Maya (young woman, long wavy dark-brown hair)") and props.
  Fields you give the actor win (name, height, props).
- **Prop**: a prop entry `{"type": "red_cup", "hand": "r"}` uses a saved prop (a built-in shape with its own
  size and look, e.g. "red paper coffee cup in the right hand").
- **Project**: groups shots and library items. `save_shot` with `"project"` files the shot under it;
  `library_list` with a project shows that project's items plus shared ones.

library_save body: `{"kind": "sets"|"characters"|"props"|"projects", "name", "desc", "project"?, "data"}` where data is
- sets `{"base": "milan", "remove": ["table_*", "lamp_*"], "add": [{"type": "box", "at": [x, y, z], "size": [w, d, h], "rot": deg}]}`
- characters `{"height": 1.7, "look": "how they look", "props": [{"type": "phone", "hand": "r"}]}`
- props `{"base": "phone|book|cup|bottle|bag|box", "size": [w, l, t] (box only), "look": "...", "hand": "r"|"l"}`
- projects `{"notes": "..."}`

## Saved shots and director notes

A person can open a shot in Previz Studio, change it, and leave notes pinned to an exact frame (for example "f72 (3.00 s), maya: turns too early").
- `load_shot` returns the recipe and its notes. Each note has `id`, `frame`, `t` (seconds), `actor`, `text`, `on` (scene or render) and `resolved`.
- Fix what each open note asks in the recipe, `save_shot` with the same name, then `resolve_note` with a short `reply` saying what you changed.
- `t` is seconds from the start of the shot. To find the move under a note, take the actor's last move whose `at` is at or before `t`; a pose key time inside that move is `t - at`.

## Checks returned by plan_shot / render_shot
CAMERA_INSIDE, HIDDEN (subject behind an object while the camera looks at it), OUT_OF_FRAME,
TOO_CLOSE (object within 0.6 m of the lens), OVERLAP (two bodies pass through each other: spines < 0.14 m apart;
touching is fine), JUMP (bad move
join), FX_FILLS_FRAME, NO_REVEAL (a pan target was already in frame). `ok` is false when any of
the first six appear. Fix and plan again before rendering. POSE_LIMIT (a custom-motion value was
clamped or a reach was too far) is a warning only.

## Using the output with H3 Lite (WaveSpeed)
depth.mp4 = reference video. room_clay.png (lit grey clay, older renders: room.png = depth) = layout for the
start photo (Seedream edit with character refs + that image). Send H3 Lite only ONE start photo plus depth.mp4;
extra face photos get flagged. clay.mp4 / first_clay.png = the same shot as a lit grey clay render (real body
shapes, light, shadows): show it to a vision model that writes the prompts, or to a person checking the shot.

Guide quality options (top level of the recipe, all optional):
- `guide_body`: "figure" (default: each person is a skinned low-poly body, their `figure` or a default one, so
  the depth shows head, hair, clothes, hands and feet) or "mannequin" (the old cylinder figure).
- `depth`: "inverse" (default: near things get more grey levels, like Depth Anything) or "linear".
- `clay`: true (default) renders clay.mp4 at `clay_scale` 40 (% of the frame size), `clay_samples` 6, every
  `clay_step` 2nd frame. false skips it (faster). `depth_samples` (default 3) smooths the depth edges.
Prompt: plan_shot and get_shot return `video_prompt`, written from the recipe (lens, camera move, each person's
actions with times, props). Use it as the H3 Lite prompt and add the look (outfit, light, mood) at the end.
