"""Custom motion: keyed pose layers on top of a motion-capture move.

A move can carry "layers": a list of keys, each at a time t (seconds from the start of the move).
A key sets any of these controls (all optional). Missing controls stay as the motion capture does them.

  torso   {"bend": deg forward, "side": deg lean to her left (+) / right (-), "turn": deg to her left (+)}
          the whole spine, bending at the hips
  chest   {"bend": deg, "side": deg, "turn": deg}       the upper back only, bending at the waist (slouch, arch back
          with bend < 0, twist the shoulders while the hips face ahead). Adds to torso.
  neck    {"nod": deg, "tilt": deg, "turn": deg}        bends at the base of the neck (jut the head forward, crane)
  head    {"nod": deg down (+) / up (-), "tilt": deg to her left (+), "turn": deg to her left (+)}
          turns at the top of the neck. Adds to neck.
  hips    {"down": m, "forward": m, "left": m,          feet stay planted (crouch, sit, lunge)
           "turn": deg to her left (+), "tilt": deg (+ raises her left hip, a hip drop / sway)}
  shoulders {"up": m, "forward": m,                     shrug / hunch both shoulders
             "up_l", "up_r", "forward_l", "forward_r": m}  one shoulder only
  root    {"up": m, "forward": m, "left": m, "turn": deg, "pitch": deg, "roll": deg}  the WHOLE body, applied last:
          up lifts her off the floor (jumps, being lifted), forward/left slide her, turn spins her to her left (+),
          pitch tips her about the floor point under her pelvis: + falls forward (90 = face down),
          - falls back (-90 = lying on her back), roll + tips her onto her left side (90 = lying on it).
          "pivot": m, height of the turning point above the floor (default 0 = the floor, for falls; 0.95 = her hips,
          for flips and cartwheels). When she is tipped over she rests on the floor surface by herself (no need to add up).
  arm_l / arm_r  angles {"side": deg out from the body (90 = level), "front": deg forward (90 = level,
                          180 = straight up), "elbow": deg bend (0 = straight),
                          "twist": deg the forearm turns from bending forward (0) to bending up (90), e.g. a wave}
                 any arm key may add "elbow_out": deg, swinging the elbow out (+) or in toward the ribs (-) around the
                 shoulder-to-wrist line while the hand stays put (chicken wing, elbow up on a door frame)
                 or reach {"to": anchor, "forward": m, "up": m, "left": m}  (anchor list below) or
                    {"forward": m, "up": m, "left": m} measured from the floor under her pelvis, or
                    {"at": [forward, left, up]}: the wrist at that point, from the floor under her pelvis
                    (what dragging a hand in Previz Studio writes)
  leg_l / leg_r  {"lift": m, "forward": m, "out": m}      move that foot (knee bends by itself), or
                 {"at": [forward, left, up]}               put the ankle at that point, from the floor under her pelvis
                 any leg key may add "knee": deg, turning the knee out (+) or in (-) around the hip-to-ankle line
  foot_l / foot_r {"point": deg toes down (+) / up (-), "turn": deg toes out (+) / in (-),
                   "heel_up": m (0-0.18) rise onto the ball of the foot (tiptoe, push off, kneel on the toes)}
  hand_l / hand_r {"shape": relaxed|open|fist|point|peace|thumbs_up|cup|claw,
                   "curl": [thumb, index, middle, ring, pinky] each 0 (straight) .. 1 (relaxed) .. 3.4 (closed),
                           overrides the shape finger by finger,
                   "bend": deg wrist bends the palm toward the inside of the forearm (+) / back (-),
                   "side": deg wrist bends toward the thumb (+) / little finger (-),
                   "twist": deg turns the hand about the forearm (+ = palm turns up when the arm hangs in front)}
                  wrist angles alone keep the clip's own fingers
  w        weight 0-1 of this key's arm/leg/hand controls against the motion capture (default 1)
  pose     a named pose from POSES (its controls fill in what the key does not set)

A control a key leaves out counts as 0 (upright, standing) for that key, so repeat root values on later keys to stay
down. Values ease smoothly from key to key and hold after the last key. Hand and foot positions follow a smooth
curve through all their keys (no stop at each key; it slows only where it holds still or at the first and
last key), and a foot that moves along the floor between two keys lifts in a small step. Before a control's first key the
motion capture plays, and the control eases in over the 0.5 s before that key (a key at t=0 is there
from the start). A key with w=0 hands a control back to the motion capture. Body-relative directions
(forward, left, up) are hers, so they keep working whichever way she faces in the shot.
Internally all points are in "maya" axes (y up).
Body points: the 18 OpenPose points plus heel and toe tip of each foot and two spine points (waist, chest), so the
mannequin bends at the waist and the feet point, turn and rise on the toes.
"""
import math

import numpy as np

from .bvh import ALL, FACE, _hand_points

I = {n: k for k, n in enumerate(ALL)}
FACE_IDX = [I[n] for n in ("nose", "r_eye", "l_eye", "r_ear", "l_ear")]
UPPER = [I[n] for n in ("neck", "r_shoulder", "r_elbow", "r_wrist", "l_shoulder", "l_elbow", "l_wrist", "chest")] + FACE_IDX
FOOT = {"r": [I["r_heel"], I["r_toe"]], "l": [I["l_heel"], I["l_toe"]]}

LEAD_IN = 0.5
CONTROLS = ("root", "torso", "chest", "neck", "head", "hips", "shoulders", "arm_l", "arm_r", "leg_l", "leg_r",
            "foot_l", "foot_r", "hand_l", "hand_r")

LIMITS = {   # wide on purpose: anything a body (or a stunt) can do. Values outside are clamped with a warning.
    ("torso", "bend"): (-120, 160), ("torso", "side"): (-90, 90), ("torso", "turn"): (-180, 180),
    ("head", "nod"): (-90, 100), ("head", "tilt"): (-80, 80), ("head", "turn"): (-150, 150),
    ("hips", "down"): (-0.3, 1.0), ("hips", "forward"): (-1.0, 1.0), ("hips", "left"): (-1.0, 1.0),
    ("shoulders", "up"): (-0.15, 0.2), ("shoulders", "forward"): (-0.12, 0.15),
    ("shoulders", "up_l"): (-0.15, 0.2), ("shoulders", "up_r"): (-0.15, 0.2),
    ("shoulders", "forward_l"): (-0.12, 0.15), ("shoulders", "forward_r"): (-0.12, 0.15),
    ("chest", "bend"): (-60, 90), ("chest", "side"): (-45, 45), ("chest", "turn"): (-80, 80),
    ("neck", "nod"): (-60, 70), ("neck", "tilt"): (-50, 50), ("neck", "turn"): (-80, 80),
    ("hips", "turn"): (-70, 70), ("hips", "tilt"): (-35, 35),
    ("leg", "knee"): (-60, 80), ("arm", "elbow_out"): (-100, 100),
    ("foot", "point"): (-60, 90), ("foot", "turn"): (-60, 90), ("foot", "heel_up"): (0.0, 0.18),
    ("hand", "bend"): (-85, 85), ("hand", "side"): (-40, 40), ("hand", "twist"): (-150, 150),
    ("arm", "side"): (-90, 200), ("arm", "twist"): (-180, 180), ("arm", "front"): (-120, 230), ("arm", "elbow"): (-10, 170),
    ("leg", "lift"): (-0.1, 1.8), ("leg", "forward"): (-1.6, 1.6), ("leg", "out"): (-0.8, 1.4),
    ("root", "up"): (-2.0, 6.0), ("root", "forward"): (-10.0, 10.0), ("root", "left"): (-10.0, 10.0),
    ("root", "turn"): (-1440, 1440), ("root", "pitch"): (-1080, 1080), ("root", "roll"): (-1080, 1080), ("root", "pivot"): (0.0, 2.0),
}
SHAPES = {   # curl multipliers: thumb, index, middle, ring, pinky  (1 = relaxed)
    "relaxed": (1, 1, 1, 1, 1), "open": (0.1, 0.05, 0.05, 0.05, 0.05), "fist": (2.0, 3.4, 3.4, 3.4, 3.4),
    "point": (2.0, 0.0, 3.4, 3.4, 3.4), "peace": (2.0, 0.0, 0.0, 3.4, 3.4), "thumbs_up": (-0.4, 3.4, 3.4, 3.4, 3.4),
    "cup": (1.4, 1.8, 1.8, 1.8, 1.8), "claw": (1.2, 2.2, 2.2, 2.2, 2.2),
}
ANCHORS = ["head_top", "forehead", "face", "mouth", "chin", "ear_l", "ear_r", "neck", "shoulder_l", "shoulder_r",
           "chest", "chest_l", "chest_r", "belly", "hip_l", "hip_r", "pocket_l", "pocket_r", "back", "knee_l",
           "knee_r", "hand_l", "hand_r", "elbow_l", "elbow_r"]

POSES = {
    "neutral": dict(desc="Arms relaxed at the sides", arm_l=dict(side=8, front=4, elbow=10), arm_r=dict(side=8, front=4, elbow=10)),
    "hands_on_hips": dict(desc="Both hands on hips, elbows out", arm_l=dict(to="hip_l"), arm_r=dict(to="hip_r"),
                          hand_l=dict(shape="open"), hand_r=dict(shape="open")),
    "arms_crossed": dict(desc="Arms folded across the chest", arm_l=dict(to="chest_r", up=-0.12, forward=0.12, left=-0.06),
                         arm_r=dict(to="chest_l", up=-0.07, forward=0.05, left=0.07)),
    "phone_to_ear_r": dict(desc="Right hand holds a phone to the right ear", arm_r=dict(to="ear_r", forward=0.02),
                           hand_r=dict(shape="cup"), head=dict(tilt=-6)),
    "hand_on_chest_r": dict(desc="Right hand flat on the chest (sincere, touched)", arm_r=dict(to="chest_l", forward=0.05),
                            hand_r=dict(shape="open")),
    "point_forward_r": dict(desc="Points forward with the right hand", arm_r=dict(side=12, front=85, elbow=8), hand_r=dict(shape="point")),
    "hands_up": dict(desc="Both hands up (surrender, celebrate)", arm_l=dict(side=35, front=150, elbow=40),
                     arm_r=dict(side=35, front=150, elbow=40), hand_l=dict(shape="open"), hand_r=dict(shape="open")),
    "cover_face": dict(desc="Hides the face in both hands", arm_l=dict(to="face", forward=0.04, left=0.04),
                       arm_r=dict(to="face", forward=0.04, left=-0.04), head=dict(nod=20), torso=dict(bend=10),
                       hand_l=dict(shape="open"), hand_r=dict(shape="open")),
    "thinking": dict(desc="Hand on chin, other arm across the waist", arm_r=dict(to="chin", forward=0.04),
                     arm_l=dict(to="belly", left=-0.1, forward=0.08), hand_r=dict(shape="fist"), head=dict(tilt=6, nod=-5)),
    "shrug": dict(desc="Shrug: palms up, shoulders raised", shoulders=dict(up=0.05),
                  arm_l=dict(side=25, front=20, elbow=95), arm_r=dict(side=25, front=20, elbow=95),
                  hand_l=dict(shape="open"), hand_r=dict(shape="open"), head=dict(tilt=8)),
    "hands_in_pockets": dict(desc="Hands in front trouser pockets", arm_l=dict(to="pocket_l"), arm_r=dict(to="pocket_r"),
                             hand_l=dict(shape="cup"), hand_r=dict(shape="cup")),
    "hands_together": dict(desc="Palms together in front of the chest (thanks, please)",
                           arm_l=dict(to="chest", forward=0.22, left=0.015), arm_r=dict(to="chest", forward=0.22, left=-0.015),
                           hand_l=dict(shape="open"), hand_r=dict(shape="open"), head=dict(nod=10)),
    "crouch": dict(desc="Low crouch, feet planted", hips=dict(down=0.38, forward=-0.1), torso=dict(bend=30)),
    "sit": dict(desc="Sitting on a chair about 45 cm high (add a box under her)", hips=dict(down=0.42, forward=-0.32),
                torso=dict(bend=-5), leg_l=dict(forward=0.1), leg_r=dict(forward=0.1)),
    "lean_back": dict(desc="Leans back, relaxed and confident", torso=dict(bend=-12), head=dict(nod=-6)),
    "look_down": dict(desc="Looks down at the ground or a phone", head=dict(nod=40), torso=dict(bend=8)),
    "wave_up_r": dict(desc="Right hand raised for a wave (key it twice with elbow 70/100 to wave)",
                      arm_r=dict(side=70, front=30, elbow=85, twist=85), hand_r=dict(shape="open")),
}
GESTURES = {   # keyed macros: list of (time offset s, controls)
    "wave_r": dict(desc="Waves with the right hand (2.2 s)", keys=[
        (0.0, dict(arm_r=dict(side=60, front=25, elbow=80, twist=85), hand_r=dict(shape="open"))),
        (0.4, dict(arm_r=dict(side=78, front=25, elbow=60, twist=85))), (0.75, dict(arm_r=dict(side=62, front=25, elbow=105, twist=85))),
        (1.1, dict(arm_r=dict(side=78, front=25, elbow=60, twist=85))), (1.45, dict(arm_r=dict(side=62, front=25, elbow=105, twist=85))),
        (2.2, dict(arm_r=dict(side=8, front=4, elbow=10), w=0.0))]),
    "nod_yes": dict(desc="Nods yes twice (1.4 s)", keys=[(0.0, dict(head=dict(nod=0))), (0.3, dict(head=dict(nod=18))),
                    (0.6, dict(head=dict(nod=-4))), (0.9, dict(head=dict(nod=16))), (1.4, dict(head=dict(nod=0)))]),
    "shake_no": dict(desc="Shakes head no (1.6 s)", keys=[(0.0, dict(head=dict(turn=0))), (0.35, dict(head=dict(turn=-25))),
                     (0.7, dict(head=dict(turn=25))), (1.05, dict(head=dict(turn=-20))), (1.6, dict(head=dict(turn=0)))]),
    "look_around": dict(desc="Looks left, then right, worried (2.4 s)", keys=[(0.0, dict(head=dict(turn=0))),
                        (0.7, dict(head=dict(turn=55, nod=-5), torso=dict(turn=15))), (1.6, dict(head=dict(turn=-55, nod=-5), torso=dict(turn=-15))),
                        (2.4, dict(head=dict(turn=0), torso=dict(turn=0)))]),
    "clap": dict(desc="Claps four times (2 s)", keys=[(0.0, dict(arm_l=dict(to="chest", forward=0.3, left=0.12), arm_r=dict(to="chest", forward=0.3, left=-0.12), hand_l=dict(shape="open"), hand_r=dict(shape="open")))] +
                 [(0.25 + 0.4 * k + d, dict(arm_l=dict(to="chest", forward=0.3, left=g), arm_r=dict(to="chest", forward=0.3, left=-g)))
                  for k in range(4) for d, g in ((0.0, 0.015), (0.2, 0.12))]),
    "shrug": dict(desc="Quick shrug (1.2 s)", keys=[(0.0, dict()), (0.4, dict(pose="shrug")), (0.8, dict(pose="shrug")),
                  (1.2, dict(pose="neutral", w=0.0))]),
}


# ---------------------------------------------------------------- whole-body poses and moves (root control)
_NEUTRAL_ARMS = dict(arm_l=dict(side=8, front=4, elbow=10), arm_r=dict(side=8, front=4, elbow=10))
_UP = dict(root=dict(up=0, forward=0, left=0, turn=0, pitch=0, roll=0), hips=dict(down=0, forward=0), torso=dict(bend=0, side=0))
_LIE_BACK = dict(root=dict(pitch=0, forward=0), hips=dict(down=0.86, forward=-0.1), torso=dict(bend=-88, side=0), head=dict(nod=-12),
                 leg_l=dict(at=[0.86, 0.1, 0.05]), leg_r=dict(at=[0.86, -0.1, 0.05]),
                 arm_l=dict(side=30, front=0, elbow=10), arm_r=dict(side=30, front=0, elbow=10))
_SIT_FLOOR = dict(root=dict(pitch=0, forward=0), hips=dict(down=0.8, forward=-0.15), torso=dict(bend=12, side=0),
                  leg_l=dict(at=[0.55, 0.12, 0.05]), leg_r=dict(at=[0.55, -0.12, 0.05]),
                  arm_l=dict(side=25, front=-25, elbow=15), arm_r=dict(side=25, front=-25, elbow=15))
_KNEEL = dict(hips=dict(down=0.42, forward=0), torso=dict(bend=0, side=0),
              leg_l=dict(at=[-0.42, 0.11, 0.04]), leg_r=dict(at=[-0.42, -0.11, 0.04]))
POSES.update({
    "lying_back": dict(desc="Lying flat on her back, face up (hips where she stood, head about 0.9 m behind)", **_LIE_BACK),
    "lying_front": dict(desc="Lying face down, head up a little, arms forward", root=dict(pitch=90, forward=-0.45),
                        head=dict(nod=-35), arm_l=dict(side=35, front=150, elbow=40), arm_r=dict(side=35, front=150, elbow=40)),
    "lying_side": dict(desc="Lying on her left side, knees a little bent", root=dict(roll=90, left=-0.1), hips=dict(down=0.12),
                       arm_l=dict(side=10, front=90, elbow=60), arm_r=dict(side=10, front=20, elbow=30)),
    "kneel": dict(desc="Kneeling on both knees, upright", **_KNEEL),
    "kneel_one": dict(desc="On one knee (right knee down, left foot forward)", hips=dict(down=0.4),
                      leg_r=dict(at=[-0.4, -0.11, 0.04]), leg_l=dict(at=[0.4, 0.13, 0.0])),
    "sit_floor": dict(desc="Sitting on the floor, legs out in front, hands behind for support", **_SIT_FLOOR),
    "airborne": dict(desc="In the air mid-jump, 0.5 m up, knees tucked, arms up", root=dict(up=0.5),
                     leg_l=dict(lift=0.25, forward=0.05), leg_r=dict(lift=0.25, forward=0.05),
                     arm_l=dict(side=30, front=150, elbow=20), arm_r=dict(side=30, front=150, elbow=20)),
    "upside_down": dict(desc="Upside down, hands on the floor (handstand)", root=dict(pitch=180, pivot=0.95, up=0.25),
                        arm_l=dict(side=15, front=175, elbow=5), arm_r=dict(side=15, front=175, elbow=5)),
})


def _keys(*ks):
    return [(t, dict(c)) for t, c in ks]


def _merge(*ds):
    out = {}
    for d in ds:
        for k, v in d.items():
            out[k] = dict(v) if isinstance(v, dict) else v
    return out


_lie_down = _keys(
    (0.0, _merge(_UP, _NEUTRAL_ARMS, dict(leg_l=dict(lift=0), leg_r=dict(lift=0)))),
    (0.9, _merge(_SIT_FLOOR, dict(hips=dict(down=0.55, forward=-0.1), torso=dict(bend=30, side=0),
                                  leg_l=dict(at=[0.2, 0.12, 0.05]), leg_r=dict(at=[0.2, -0.12, 0.05])))),
    (1.6, _merge(_SIT_FLOOR, dict(torso=dict(bend=-30, side=0), arm_l=dict(side=35, front=-35, elbow=30),
                                  arm_r=dict(side=35, front=-35, elbow=30)))),
    (2.4, dict(_LIE_BACK)),
)
GESTURES.update({
    "jump": dict(desc="Jumps straight up about 0.5 m and lands (1.4 s)", keys=_keys(
        (0.0, dict(root=dict(up=0), hips=dict(down=0), torso=dict(bend=0), **_NEUTRAL_ARMS)),
        (0.35, dict(root=dict(up=0), hips=dict(down=0.24, forward=-0.05), torso=dict(bend=25),
                    arm_l=dict(side=12, front=-45, elbow=15), arm_r=dict(side=12, front=-45, elbow=15))),
        (0.62, dict(root=dict(up=0.5), hips=dict(down=0), torso=dict(bend=-4), leg_l=dict(lift=0.15), leg_r=dict(lift=0.15),
                    arm_l=dict(side=25, front=160, elbow=10), arm_r=dict(side=25, front=160, elbow=10))),
        (0.88, dict(root=dict(up=0), hips=dict(down=0.22), torso=dict(bend=18), leg_l=dict(lift=0), leg_r=dict(lift=0),
                    arm_l=dict(side=20, front=50, elbow=25), arm_r=dict(side=20, front=50, elbow=25))),
        (1.4, dict(root=dict(up=0), hips=dict(down=0), torso=dict(bend=0), leg_l=dict(lift=0), leg_r=dict(lift=0), w=0.0,
                   **_NEUTRAL_ARMS)))),
    "hop": dict(desc="A small happy hop, 0.2 m (0.8 s)", keys=_keys(
        (0.0, dict(root=dict(up=0), hips=dict(down=0))), (0.18, dict(root=dict(up=0), hips=dict(down=0.1))),
        (0.38, dict(root=dict(up=0.2), hips=dict(down=0))), (0.58, dict(root=dict(up=0), hips=dict(down=0.08))),
        (0.8, dict(root=dict(up=0), hips=dict(down=0))))),
    "spin": dict(desc="Spins once to her left on the spot (1.0 s)", keys=_keys(
        (0.0, dict(root=dict(turn=0))), (1.0, dict(root=dict(turn=360))), (1.0005, dict(root=dict(turn=0))))),
    "fall_back": dict(desc="Falls backward: sits down hard and ends lying on her back (1.6 s; add pose lying_back after to stay down)",
                      keys=_keys(
        (0.0, _merge(_UP, _NEUTRAL_ARMS, dict(leg_l=dict(lift=0), leg_r=dict(lift=0)))),
        (0.3, _merge(_UP, dict(hips=dict(down=0.15, forward=0), torso=dict(bend=15, side=0), leg_l=dict(lift=0), leg_r=dict(lift=0),
                               arm_l=dict(side=20, front=70, elbow=20), arm_r=dict(side=20, front=70, elbow=20)))),
        (0.75, dict(hips=dict(down=0.6, forward=-0.25), torso=dict(bend=20, side=0), leg_l=dict(at=[0.3, 0.12, 0.08]),
                    leg_r=dict(at=[0.35, -0.12, 0.15]), arm_l=dict(side=45, front=60, elbow=20), arm_r=dict(side=45, front=60, elbow=20))),
        (1.1, dict(hips=dict(down=0.84, forward=-0.15), torso=dict(bend=-40, side=0), leg_l=dict(at=[0.6, 0.12, 0.2]),
                   leg_r=dict(at=[0.65, -0.12, 0.3]), arm_l=dict(side=70, front=30, elbow=15), arm_r=dict(side=70, front=30, elbow=15))),
        (1.6, dict(_LIE_BACK)))),
    "fall_forward": dict(desc="Falls forward onto her hands and lies face down (1.4 s)", keys=_keys(
        (0.0, _merge(_UP, _NEUTRAL_ARMS)),
        (0.3, _merge(_UP, dict(hips=dict(down=0.15, forward=0), torso=dict(bend=20, side=0),
                               arm_l=dict(side=15, front=90, elbow=20), arm_r=dict(side=15, front=90, elbow=20)))),
        (0.8, dict(root=dict(pitch=50, forward=-0.15), hips=dict(down=0.3, forward=0), torso=dict(bend=10, side=0),
                   arm_l=dict(side=20, front=120, elbow=25), arm_r=dict(side=20, front=120, elbow=25))),
        (1.4, dict(root=dict(pitch=90, forward=-0.45), hips=dict(down=0, forward=0), torso=dict(bend=0, side=0), head=dict(nod=-35),
                   arm_l=dict(side=35, front=150, elbow=40), arm_r=dict(side=35, front=150, elbow=40))))),
    "lie_down": dict(desc="Sits down and lies back on the floor, ends on her back (2.4 s)", keys=_lie_down),
    "get_up": dict(desc="From lying on her back: sits up and stands (2.4 s)", keys=[(round(2.4 - t, 4), c) for t, c in reversed(_lie_down)]
                   [:-1] + [(2.4, dict(_lie_down[0][1], w=0.0))]),
    "kneel_down": dict(desc="Goes down onto both knees and stays (1.2 s; add pose kneel after to stay)", keys=_keys(
        (0.0, dict(hips=dict(down=0, forward=0), torso=dict(bend=0, side=0), leg_l=dict(lift=0), leg_r=dict(lift=0))),
        (0.6, dict(hips=dict(down=0.3, forward=0), torso=dict(bend=10, side=0), leg_l=dict(at=[-0.3, 0.11, 0.1]), leg_r=dict(lift=0))),
        (1.2, dict(_KNEEL)))),
    "sit_down_floor": dict(desc="Sits down on the floor, legs out (1.6 s; add pose sit_floor after to stay)", keys=_keys(
        (0.0, _merge(_UP, _NEUTRAL_ARMS, dict(leg_l=dict(lift=0), leg_r=dict(lift=0)))),
        (0.8, _merge(_SIT_FLOOR, dict(hips=dict(down=0.55, forward=-0.1), torso=dict(bend=30, side=0),
                                      leg_l=dict(at=[0.2, 0.12, 0.05]), leg_r=dict(at=[0.2, -0.12, 0.05])))),
        (1.6, dict(_SIT_FLOOR)))),
    "stumble": dict(desc="Trips, lurches forward and catches herself (1.4 s)", keys=_keys(
        (0.0, _merge(_UP, _NEUTRAL_ARMS)),
        (0.35, dict(root=dict(pitch=18, forward=0.25), torso=dict(bend=25), hips=dict(down=0.1),
                    arm_l=dict(side=50, front=80, elbow=20), arm_r=dict(side=50, front=60, elbow=20))),
        (0.7, dict(root=dict(pitch=8, forward=0.45), torso=dict(bend=15), hips=dict(down=0.15))),
        (1.4, dict(root=dict(pitch=0, forward=0.5), torso=dict(bend=0), hips=dict(down=0), w=0.0, **_NEUTRAL_ARMS)))),
    "cartwheel": dict(desc="Cartwheel to her left, ending about 1.6 m to the left (1.6 s)", keys=_keys(
        (0.0, dict(root=dict(roll=0, left=0, up=0, pivot=0.95), **_NEUTRAL_ARMS)),
        (0.25, dict(root=dict(roll=0, left=0, up=0, pivot=0.95), arm_l=dict(side=170, front=0, elbow=0), arm_r=dict(side=170, front=0, elbow=0))),
        (0.8, dict(root=dict(roll=180, left=0.8, up=0.2, pivot=0.95), arm_l=dict(side=170, front=0, elbow=0),
                   arm_r=dict(side=170, front=0, elbow=0), leg_l=dict(out=0.3, lift=0.2), leg_r=dict(out=0.3, lift=0.2))),
        (1.35, dict(root=dict(roll=360, left=1.6, up=0, pivot=0.95), arm_l=dict(side=150, front=0, elbow=10),
                    arm_r=dict(side=150, front=0, elbow=10), leg_l=dict(out=0, lift=0), leg_r=dict(out=0, lift=0))),
        (1.3505, dict(root=dict(roll=0, left=1.6, up=0, pivot=0.95))),
        (1.6, dict(root=dict(roll=0, left=1.6, up=0, pivot=0.95), w=0.0, **_NEUTRAL_ARMS)))),
    "backflip": dict(desc="Standing backflip, lands where she started (1.3 s)", keys=_keys(
        (0.0, dict(root=dict(pitch=0, up=0, pivot=0.95), hips=dict(down=0), torso=dict(bend=0), **_NEUTRAL_ARMS)),
        (0.3, dict(root=dict(pitch=0, up=0, pivot=0.95), hips=dict(down=0.25), torso=dict(bend=20),
                   arm_l=dict(side=10, front=-40, elbow=10), arm_r=dict(side=10, front=-40, elbow=10))),
        (0.55, dict(root=dict(pitch=-150, up=0.9, pivot=0.95), hips=dict(down=0.3), torso=dict(bend=35), leg_l=dict(lift=0.3),
                    leg_r=dict(lift=0.3), arm_l=dict(side=20, front=170, elbow=10), arm_r=dict(side=20, front=170, elbow=10))),
        (0.85, dict(root=dict(pitch=-300, up=0.6, pivot=0.95), hips=dict(down=0.3), torso=dict(bend=20), leg_l=dict(lift=0.1),
                    leg_r=dict(lift=0.1))),
        (1.05, dict(root=dict(pitch=-360, up=0, pivot=0.95), hips=dict(down=0.25), torso=dict(bend=15), leg_l=dict(lift=0),
                    leg_r=dict(lift=0))),
        (1.0505, dict(root=dict(pitch=0, up=0, pivot=0.95))),
        (1.3, dict(root=dict(pitch=0, up=0, pivot=0.95), hips=dict(down=0), torso=dict(bend=0), leg_l=dict(lift=0), leg_r=dict(lift=0),
                   w=0.0, **_NEUTRAL_ARMS)))),
})


SIDE_SIGN, FRONT_SIGN = 1, 1   # fixed by the unit test below


def _rot(axis, deg):
    """Rotation matrix about a unit axis (Rodrigues)."""
    a = np.asarray(axis, float); a = a / (np.linalg.norm(a) + 1e-12)
    th = math.radians(deg); c, s = math.cos(th), math.sin(th)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + s * K + (1 - c) * K @ K


def _align(u, v):
    """Rotation taking direction u to direction v."""
    u = u / (np.linalg.norm(u) + 1e-12); v = v / (np.linalg.norm(v) + 1e-12)
    c = float(np.clip(u @ v, -1, 1))
    ax = np.cross(u, v)
    if np.linalg.norm(ax) < 1e-8:
        return np.eye(3) if c > 0 else _rot(np.array([0, 1.0, 0]) if abs(u[1]) < 0.9 else np.array([1.0, 0, 0]), 180)
    return _rot(ax, math.degrees(math.acos(c)))


def _norm(v):
    return v / (np.linalg.norm(v) + 1e-12)


def _ease(t):
    t = min(1.0, max(0.0, t))
    return t * t * (3 - 2 * t)


def _clamp(group, key, v, warn):
    lo, hi = LIMITS.get((group, key), (-1e9, 1e9))
    if v < lo or v > hi:
        warn.add(f"{group}.{key}={v:g} limited to {lo:g}..{hi:g}")
        return min(hi, max(lo, v))
    return v


def _swing(v, axis, deg, toward):
    """Rotate vector v about the unit axis by deg, the + direction being the one that moves v toward `toward`."""
    perp = v - axis * (v @ axis)
    sgn = 1.0 if (np.cross(axis, perp) @ toward) >= 0 else -1.0
    return _rot(axis, sgn * deg) @ v


def ik2(S, Wt, L1, L2, pole):
    """Two-bone IK: elbow/knee position for root S, end target Wt, pole hint point. Returns (E, W, reached)."""
    d = Wt - S
    dist = float(np.linalg.norm(d))
    dirv = _norm(d) if dist > 1e-6 else np.array([0, -1.0, 0])
    lo, hi = abs(L1 - L2) + 1e-3, (L1 + L2) * 0.999
    reached = dist <= hi + 0.02
    dist = min(hi, max(lo, dist))
    W = S + dirv * dist
    a = (L1 * L1 - L2 * L2 + dist * dist) / (2 * dist)
    h = math.sqrt(max(0.0, L1 * L1 - a * a))
    p = pole - S
    perp = p - dirv * (p @ dirv)
    if np.linalg.norm(perp) < 1e-6:
        perp = np.cross(dirv, np.array([1.0, 0, 0]))
    E = S + dirv * a + _norm(perp) * h
    return E, W, reached


# ---------------------------------------------------------------- key normalisation

def expand(layers, gestures_at=None):
    """Turn a move's layers (keys, poses, gestures) into a sorted list of plain keys."""
    keys = []
    for k in layers or []:
        k = dict(k)
        if "gesture" in k:
            g = GESTURES.get(k["gesture"])
            if g is None:
                raise ValueError(f"unknown gesture '{k['gesture']}'. Gestures: {', '.join(GESTURES)}")
            t0 = float(k.get("t", 0))
            for dt, ctl in g["keys"]:
                kk = dict(ctl); kk["t"] = t0 + dt
                keys.append(kk)
            continue
        if "t" not in k:
            raise ValueError("every layer key needs 't' (seconds from the start of the move)")
        keys.append(k)
    out = []
    for k in keys:
        k = dict(k)
        if "pose" in k:
            p = POSES.get(k["pose"])
            if p is None:
                raise ValueError(f"unknown pose '{k['pose']}'. Poses: {', '.join(POSES)}")
            for c, v in p.items():
                if c != "desc" and c not in k:
                    k[c] = dict(v)
        for c in k:
            if c in ("t", "w", "pose"):
                continue
            if c not in CONTROLS:
                raise ValueError(f"unknown layer control '{c}'")
            if not isinstance(k[c], dict):
                raise ValueError(f"layer control '{c}' must be an object of values")
            if c.startswith("hand") and k[c].get("shape", "relaxed") not in SHAPES:
                raise ValueError(f"unknown hand shape '{k[c].get('shape')}'. Shapes: {', '.join(SHAPES)}")
            if c.startswith("hand") and "curl" in k[c]:
                cu = k[c]["curl"]
                if not (isinstance(cu, (list, tuple)) and len(cu) == 5 and all(isinstance(x, (int, float)) and -0.5 <= x <= 4 for x in cu)):
                    raise ValueError(f"{c}.curl must be 5 numbers [thumb, index, middle, ring, pinky], 0 straight .. 3.4 closed")
            if c.startswith("arm") and "to" in k[c] and k[c]["to"] not in ANCHORS:
                raise ValueError(f"unknown reach anchor '{k[c]['to']}'. Anchors: {', '.join(ANCHORS)}")
            if (c.startswith("arm") or c.startswith("leg")) and "at" in k[c]:
                at = k[c]["at"]
                if not (isinstance(at, (list, tuple)) and len(at) == 3 and all(isinstance(x, (int, float)) for x in at)
                        and abs(at[0]) <= 3 and abs(at[1]) <= 3 and -0.5 <= at[2] <= 3.5):
                    raise ValueError(f"{c}.at must be [forward, left, up] in metres from the floor under her pelvis")
        out.append(k)
    if len(out) > 400:
        raise ValueError("too many layer keys (400 max)")
    out.sort(key=lambda k: float(k["t"]))
    return out


# ---------------------------------------------------------------- the rig

class Rig:
    def __init__(self, keys, fix=None):
        self.keys = keys
        self.fix = fix or {}      # constant corrections of the base clip, e.g. {"head": {"turn": 28}}
        self.warn = set()
        self.ctrl = {}
        for c in CONTROLS:
            ks = [(float(k["t"]), k[c], float(k.get("w", 1.0))) for k in keys if c in k]
            if ks:
                self.ctrl[c] = ks

    def _span(self, c, t):
        """Neighbouring keys of control c around time t and the eased blend factor."""
        ks = self.ctrl[c]
        t0 = ks[0][0]
        if t <= t0:
            if t0 <= 1e-6:
                return ks[0], ks[0], 0.0
            lead = min(LEAD_IN, t0)            # ease in from the motion capture before the first key
            pre = (t0 - lead, {}, 0.0)
            if t <= t0 - lead:
                return pre, pre, 0.0
            return pre, ks[0], _ease((t - (t0 - lead)) / lead)
        for a, b in zip(ks, ks[1:]):
            if a[0] <= t <= b[0]:
                if b[0] - a[0] < 0.005:        # two keys at (almost) the same time: an instant cut, e.g. 360 -> 0 after a spin
                    return a, b, 1.0
                return a, b, _ease((t - a[0]) / max(1e-3, b[0] - a[0]))
        return ks[-1], ks[-1], 0.0

    def _curve(self, c, t, point):
        """Smooth curve through the positions of control c's keys (point(key) -> 3-vector) at time t.
        Returns None outside the keyed span (the caller eases in/out of the motion capture there)."""
        ks = self.ctrl[c]
        for i in range(len(ks) - 1):
            if ks[i][0] <= t <= ks[i + 1][0]:
                break
        else:
            return None
        t1, t2 = ks[i][0], ks[i + 1][0]
        P1, P2 = point(ks[i][1]), point(ks[i + 1][1])
        dt = max(1e-3, t2 - t1)

        def tangent(j, Pj):
            if j <= 0 or j >= len(ks) - 1:
                return np.zeros(3)                      # first and last key: ease
            Pa, Pb = point(ks[j - 1][1]), point(ks[j + 1][1])
            if np.linalg.norm(Pj - Pa) < 1e-3 or np.linalg.norm(Pb - Pj) < 1e-3:
                return np.zeros(3)                      # next to a hold: stop there, no overshoot
            return (Pb - Pa) / max(1e-3, ks[j + 1][0] - ks[j - 1][0])
        m1, m2 = tangent(i, P1) * dt, tangent(i + 1, P2) * dt
        u = (t - t1) / dt
        if not m1.any() and not m2.any():
            u = _ease(u)
            return P1 * (1 - u) + P2 * u
        u2, u3 = u * u, u * u * u
        return (2 * u3 - 3 * u2 + 1) * P1 + (u3 - 2 * u2 + u) * m1 + (-2 * u3 + 3 * u2) * P2 + (u3 - u2) * m2

    def _scalar(self, c, t, group):
        a, b, u = self._span(c, t)
        keys = set(a[1]) | set(b[1])
        return {k: _clamp(group, k, float(a[1].get(k, 0)) * (1 - u) + float(b[1].get(k, 0)) * u, self.warn)
                for k in keys if k not in ("shape", "curl", "to", "at")}

    def active(self):
        return bool(self.ctrl) or bool(self.fix)

    # ------------------------------------------------------------------
    def apply(self, t, body, hands, head_c, hR):
        if not self.ctrl and not self.fix:
            return body, hands, head_c, hR
        body, hands, head_c, hR = body.copy(), hands.copy(), head_c.copy(), hR.copy()
        up_w = np.array([0, 1.0, 0])
        lh, rh = body[I["l_hip"]], body[I["r_hip"]]
        pel = (lh + rh) / 2
        left = lh - rh; left[1] = 0; left = _norm(left)
        fwd = np.cross(left, up_w)
        pel0 = pel.copy()
        orig = body.copy()
        orig_hands = hands.copy()

        def rotate_upper(R, pivot):
            nonlocal head_c, hR
            for k in UPPER:
                body[k] = pivot + R @ (body[k] - pivot)
            hands[:] = pivot + (hands - pivot) @ R.T
            head_c = pivot + R @ (head_c - pivot)
            hR = R @ hR

        # hips: move the whole upper body; legs solved later with feet planted
        if "hips" in self.ctrl:
            v = self._scalar("hips", t, "hips")
            off = -up_w * v.get("down", 0) + fwd * v.get("forward", 0) + left * v.get("left", 0)
            for k in UPPER + [I["r_hip"], I["l_hip"], I["waist"]]:
                body[k] = body[k] + off
            hands += off; head_c = head_c + off
            pel = pel + off
            if v.get("turn") or v.get("tilt"):     # the pelvis alone turns / drops a side; the legs follow by IK
                Rh = _rot(up_w, v.get("turn", 0)) @ _rot(fwd, v.get("tilt", 0))
                for k in (I["r_hip"], I["l_hip"]):
                    body[k] = pel + Rh @ (body[k] - pel)
        # torso
        if "torso" in self.ctrl:
            v = self._scalar("torso", t, "torso")
            Rlean = _rot(fwd, -v.get("side", 0)) @ _rot(left, v.get("bend", 0))
            R = _rot(up_w, v.get("turn", 0)) @ Rlean
            piv = pel + up_w * 0.1
            rotate_upper(R, piv)
            body[I["waist"]] = piv + R @ (body[I["waist"]] - piv)
            # arms keep hanging with gravity: undo the lean on each arm about its shoulder
            Rinv = _rot(up_w, v.get("turn", 0)) @ Rlean.T @ _rot(up_w, -v.get("turn", 0))
            for side, kh in (("r", 0), ("l", 1)):
                Sp = body[I[side + "_shoulder"]]
                for k in (side + "_elbow", side + "_wrist"):
                    body[I[k]] = Sp + Rinv @ (body[I[k]] - Sp)
                hands[kh] = Sp + (hands[kh] - Sp) @ Rinv.T
        # chest: the upper back only, about the waist point
        if "chest" in self.ctrl:
            v = self._scalar("chest", t, "chest")
            wpt = body[I["waist"]]
            up_c = _norm(body[I["neck"]] - wpt)
            lf_c = body[I["l_shoulder"]] - body[I["r_shoulder"]]; lf_c = _norm(lf_c - up_c * (lf_c @ up_c))
            fw_c = np.cross(lf_c, up_c)
            Rlean = _rot(fw_c, -v.get("side", 0)) @ _rot(lf_c, v.get("bend", 0))
            R = _rot(up_c, v.get("turn", 0)) @ Rlean
            rotate_upper(R, wpt)
            Rinv = _rot(up_c, v.get("turn", 0)) @ Rlean.T @ _rot(up_c, -v.get("turn", 0))
            for side, kh in (("r", 0), ("l", 1)):
                Sp = body[I[side + "_shoulder"]]
                for k in (side + "_elbow", side + "_wrist"):
                    body[I[k]] = Sp + Rinv @ (body[I[k]] - Sp)
                hands[kh] = Sp + (hands[kh] - Sp) @ Rinv.T
        # shoulders (shrug, hunch; both or one side)
        if "shoulders" in self.ctrl:
            v = self._scalar("shoulders", t, "shoulders")
            fw_s = np.cross(_norm(body[I["l_shoulder"]] - body[I["r_shoulder"]]), up_w)
            for side, kh in (("r", 0), ("l", 1)):
                du = up_w * (v.get("up", 0) + v.get("up_" + side, 0)) + fw_s * (v.get("forward", 0) + v.get("forward_" + side, 0))
                for k in (side + "_shoulder", side + "_elbow", side + "_wrist"):
                    body[I[k]] = body[I[k]] + du
                hands[kh] = hands[kh] + du
        # torso frame after the torso layer
        neck = body[I["neck"]]
        up_t = _norm(neck - pel)
        left_t = body[I["l_shoulder"]] - body[I["r_shoulder"]]
        left_t = _norm(left_t - up_t * (left_t @ up_t))
        fwd_t = np.cross(left_t, up_t)
        # neck: the head and face swing about the base of the neck
        if "neck" in self.ctrl:
            v = self._scalar("neck", t, "neck")
            R = _rot(up_t, v.get("turn", 0)) @ _rot(fwd_t, -v.get("tilt", 0)) @ _rot(left_t, v.get("nod", 0))
            for k in FACE_IDX:
                body[k] = neck + R @ (body[k] - neck)
            head_c = neck + R @ (head_c - neck)
            hR = R @ hR
        # head: turns at the top of the neck
        if "head" in self.ctrl or self.fix.get("head_lock"):
            v = self._scalar("head", t, "head") if "head" in self.ctrl else {}
            R = _rot(up_t, v.get("turn", 0)) @ _rot(fwd_t, -v.get("tilt", 0)) @ _rot(left_t, v.get("nod", 0))
            k_lock = float(self.fix.get("head_lock", 0))
            if k_lock:   # bring the clip's own head turns mostly back to straight ahead
                hf = _norm(body[I["nose"]] - (body[I["r_ear"]] + body[I["l_ear"]]) / 2)
                yaw = math.degrees(math.atan2(float(hf @ left_t), float(hf @ fwd_t)))
                pitch = math.degrees(math.asin(max(-1.0, min(1.0, float(-(hf @ up_t))))))
                R = R @ _rot(left_t, -k_lock * (pitch - 4)) @ _rot(up_t, -k_lock * yaw)
            skull = neck + (head_c - neck) * 0.5
            for k in FACE_IDX:
                body[k] = skull + R @ (body[k] - skull)
            head_c = skull + R @ (head_c - skull)
            hR = R @ hR
        # legs: feet planted (or moved) under the new hips
        for side in "lr":
            c = "leg_" + side
            H, K, A = (body[I[side + n_]].copy() for n_ in ("_hip", "_knee", "_ankle"))
            L1 = float(np.linalg.norm(orig[I[side + "_knee"]] - orig[I[side + "_hip"]]))
            L2 = float(np.linalg.norm(orig[I[side + "_ankle"]] - orig[I[side + "_knee"]]))
            At = A.copy()
            if c in self.ctrl:
                a_, b_, u = self._span(c, t)
                w = a_[2] * (1 - u) + b_[2] * u
                out = left if side == "l" else -left
                floor = np.array([pel[0], 0.0, pel[2]])

                def foot(v, A=A, out=out, floor=floor):
                    if "at" in v:
                        f_, l_, u_ = (float(x) for x in v["at"])
                        return floor + fwd * f_ + left * l_ + up_w * u_
                    return A + (up_w * _clamp("leg", "lift", float(v.get("lift", 0)), self.warn)
                                + fwd * _clamp("leg", "forward", float(v.get("forward", 0)), self.warn)
                                + out * _clamp("leg", "out", float(v.get("out", 0)), self.warn))
                Fa, Fb = foot(a_[1]), foot(b_[1])
                Fc = self._curve(c, t, foot)
                F = Fa * (1 - u) + Fb * u if Fc is None else Fc
                if a_ is not b_ and a_[1] and Fc is not None:      # a foot sliding along the floor takes a step
                    d = math.hypot(*(Fb - Fa)[[0, 2]])
                    if d > 0.06 and Fa[1] < 0.2 and Fb[1] < 0.2:
                        s_ = (t - a_[0]) / max(1e-3, b_[0] - a_[0])
                        F = F + up_w * 4 * s_ * (1 - s_) * min(0.12, 0.35 * d)
                At = F * w + A * (1 - w)
            fc = "foot_" + side
            fv = self._scalar(fc, t, "foot") if fc in self.ctrl else {}
            heel_up = fv.get("heel_up", 0.0)
            if heel_up:
                At = At + up_w * heel_up * 0.75        # the ankle rises with the heel, the toes stay down
            knee = 0.0
            if c in self.ctrl:
                a_, b_, u = self._span(c, t)
                knee = _clamp("leg", "knee", float(a_[1].get("knee", 0)) * (1 - u) + float(b_[1].get("knee", 0)) * u, self.warn)
            if c in self.ctrl or "hips" in self.ctrl or heel_up:
                pole = H + fwd * 1.0 + (K - (H + A) / 2) * 0.5
                if knee:
                    out_l = left if side == "l" else -left
                    pole = H + _swing(pole - H, _norm(At - H), knee, out_l)
                E, Wp, ok = ik2(H, At, L1, L2, pole)
                if not ok and any(abs(t - k[0]) < 0.03 for k in self.ctrl.get(c, self.ctrl.get("hips", [])) or []):
                    self.warn.add(f"{c}: foot target out of reach (hips too high or foot too far)")
                body[I[side + "_knee"]], body[I[side + "_ankle"]] = E, Wp
            # the foot (heel, toe tip) goes with the ankle and keeps its direction
            Anew = body[I[side + "_ankle"]]
            d_ = Anew - A
            for k in FOOT[side]:
                body[k] = body[k] + d_
            if heel_up:
                body[FOOT[side][1]] = body[FOOT[side][1]] - up_w * heel_up * 0.75
                body[FOOT[side][0]] = body[FOOT[side][0]] + up_w * heel_up * 0.25
            if fv.get("point") or fv.get("turn"):
                ft = body[FOOT[side][1]] - Anew; ft = _norm(ft - up_w * (ft @ up_w))
                ax = _norm(np.cross(up_w, ft))                  # across the foot
                out_l = left if side == "l" else -left
                tsgn = 1.0 if (np.cross(up_w, ft) @ out_l) > 0 else -1.0   # + turn = toes out
                Rf = _rot(up_w, tsgn * fv.get("turn", 0)) @ _rot(ax, fv.get("point", 0))
                for k in FOOT[side]:
                    body[k] = Anew + Rf @ (body[k] - Anew)
        # arms
        anchors = None
        for side in "lr":
            c = "arm_" + side
            if c not in self.ctrl and "hand_" + side not in self.ctrl:
                continue
            S = body[I[side + "_shoulder"]]
            E0, W0 = body[I[side + "_elbow"]], body[I[side + "_wrist"]]
            L1 = float(np.linalg.norm(orig[I[side + "_elbow"]] - orig[I[side + "_shoulder"]]))
            L2 = float(np.linalg.norm(orig[I[side + "_wrist"]] - orig[I[side + "_elbow"]]))
            out = left_t if side == "l" else -left_t
            k_hand = 0 if side == "r" else 1
            if c in self.ctrl:
                if anchors is None:
                    anchors = self._anchors(body, hands, head_c, hR, pel, up_t, left_t, fwd_t)
                a_, b_, u = self._span(c, t)
                tgt = lambda v: self._arm_target(v, side, S, L1, L2, up_t, left_t, fwd_t, out, anchors, pel, up_w, fwd, left)
                Wa, Ea = tgt(a_[1])
                Wb, Eb = tgt(b_[1])
                w = a_[2] * (1 - u) + b_[2] * u
                Wc = self._curve(c, t, lambda v: tgt(v)[0])
                Wt = (Wa * (1 - u) + Wb * u if Wc is None else Wc) * w + W0 * (1 - w)
                pole = (Ea * (1 - u) + Eb * u) * w + E0 * (1 - w)
                E, W, ok = ik2(S, Wt, L1, L2, pole)
                if not ok and w > 0.5 and any(abs(t - k[0]) < 0.03 for k in self.ctrl[c]):   # in-betweens may graze full reach
                    self.warn.add(f"{c}: reach target is farther than her arm (moved as far as it goes)")
                eo = _clamp("arm", "elbow_out", float(a_[1].get("elbow_out", 0)) * (1 - u) + float(b_[1].get("elbow_out", 0)) * u, self.warn) * w
                if eo:
                    E = S + _swing(E - S, _norm(W - S), eo, out)
                # carry the hand with the forearm
                R = _align(W0 - E0, W - E)
                hands[k_hand] = W + (hands[k_hand] - W0) @ R.T
                body[I[side + "_elbow"]], body[I[side + "_wrist"]] = E, W
            hc = "hand_" + side
            if hc in self.ctrl:
                a_, b_, u = self._span(hc, t)
                w = a_[2] * (1 - u) + b_[2] * u
                h = hands[k_hand]
                wr = body[I[side + "_wrist"]]
                along = _norm(h[9] - h[0]); across = _norm(h[5] - h[17])
                ang = self._scalar(hc, t, "hand")
                if ang.get("bend") or ang.get("side") or ang.get("twist"):
                    fa = _norm(wr - body[I[side + "_elbow"]])            # forearm direction
                    pn = _norm(np.cross(along, across)) * (1.0 if side == "l" else -1.0)   # palm normal (fingers curl this way)
                    Rb = _rot(across, (1.0 if np.cross(across, along) @ pn >= 0 else -1.0) * ang.get("bend", 0) * w)   # + = flex toward the palm
                    Rs = _rot(pn, (1.0 if np.cross(pn, along) @ across >= 0 else -1.0) * ang.get("side", 0) * w)      # + = toward the thumb
                    Rt = _rot(fa, (1.0 if side == "r" else -1.0) * ang.get("twist", 0) * w)                          # + = palm turns up (supinate)
                    Rw = Rt @ Rb @ Rs
                    h = wr + (h - wr) @ Rw.T
                    along = _norm(h[9] - h[0]); across = _norm(h[5] - h[17])
                def curls_of(v):
                    c_ = np.array(SHAPES[v.get("shape", "relaxed")], float)
                    if "curl" in v:
                        c_ = np.array([float(x) for x in v["curl"]])
                    return c_
                if any(("shape" in k_[1] or "curl" in k_[1]) for k_ in self.ctrl[hc]):
                    curls = (curls_of(a_[1]) * (1 - u) + curls_of(b_[1]) * u) * w + np.ones(5) * (1 - w)
                    hands[k_hand] = _hand_points(wr, wr + along, wr + across, side, curls=curls)
                else:
                    hands[k_hand] = h
        # root: the whole body, last (jump, spin, fall, lie down, be carried)
        if "root" in self.ctrl:
            v = self._scalar("root", t, "root")
            pitch, roll = v.get("pitch", 0.0), v.get("roll", 0.0)
            R = _rot(up_w, v.get("turn", 0)) @ _rot(fwd, -roll) @ _rot(left, pitch)
            piv = np.array([pel0[0], v.get("pivot", 0.0), pel0[2]])
            # tipped over: joint centres would sink into the floor, so rest the body on its surface
            rest = 0.11 * max(abs(math.sin(math.radians(pitch))), abs(math.sin(math.radians(roll))))
            off = up_w * (v.get("up", 0) + rest) + fwd * v.get("forward", 0) + left * v.get("left", 0)
            body = piv + (body - piv) @ R.T + off
            hands = piv + (hands - piv) @ R.T + off
            head_c = piv + R @ (head_c - piv) + off
            hR = R @ hR
        return body, hands, head_c, hR

    # ------------------------------------------------------------------
    def _anchors(self, body, hands, head_c, hR, pel, up, left, fwd):
        g = lambda n: body[I[n]]
        nose = g("nose")
        A = {
            "head_top": head_c + up * 0.13, "forehead": head_c + fwd * 0.10 + up * 0.05, "face": nose + fwd * 0.03,
            "mouth": nose - up * 0.045 + fwd * 0.02, "chin": nose - up * 0.09 + fwd * 0.01,
            "ear_l": g("l_ear") + left * 0.03, "ear_r": g("r_ear") - left * 0.03, "neck": g("neck") + fwd * 0.06,
            "shoulder_l": g("l_shoulder") + up * 0.03, "shoulder_r": g("r_shoulder") + up * 0.03,
            "chest": g("neck") - up * 0.17 + fwd * 0.12, "chest_l": g("neck") - up * 0.17 + fwd * 0.11 + left * 0.09,
            "chest_r": g("neck") - up * 0.17 + fwd * 0.11 - left * 0.09, "belly": pel + up * 0.17 + fwd * 0.13,
            "hip_l": g("l_hip") + left * 0.09 + up * 0.09 + fwd * 0.0, "hip_r": g("r_hip") - left * 0.09 + up * 0.09,
            "pocket_l": g("l_hip") + left * 0.06 + fwd * 0.07 - up * 0.04, "pocket_r": g("r_hip") - left * 0.06 + fwd * 0.07 - up * 0.04,
            "back": pel + up * 0.3 - fwd * 0.12, "knee_l": g("l_knee") + fwd * 0.07, "knee_r": g("r_knee") + fwd * 0.07,
            "hand_l": g("l_wrist"), "hand_r": g("r_wrist"), "elbow_l": g("l_elbow") + fwd * 0.04, "elbow_r": g("r_elbow") + fwd * 0.04,
        }
        return A

    def _arm_target(self, v, side, S, L1, L2, up, left, fwd, out, anchors, pel, up_w, fwd_p, left_p):
        """Wrist target and elbow pole for one key's arm control."""
        if "at" in v:
            f_, l_, u_ = (float(x) for x in v["at"])
            Wt = np.array([pel[0], 0.0, pel[2]]) + fwd_p * f_ + left_p * l_ + up_w * u_
            # elbow: down and out, pushed back when the hand is in front of the body
            pole_dir = -up * 1.0 + out * 0.45 - fwd * 0.2
            if u_ > float(S[1]):
                pole_dir = -up * 0.5 + out * 0.9 - fwd * 0.1
            return Wt, S + _norm(pole_dir) * L1
        if "to" in v or ("forward" in v or "up" in v or "left" in v) and not ({"side", "front", "elbow"} & set(v)):
            off = fwd * float(v.get("forward", 0)) + up * float(v.get("up", 0)) + left * float(v.get("left", 0))
            if "to" in v:
                Wt = anchors[v["to"]] + off
            else:   # from the floor under her pelvis, her directions
                base = np.array([pel[0], 0.0, pel[2]])
                Wt = base + fwd_p * float(v.get("forward", 0)) + up_w * float(v.get("up", 0)) + left_p * float(v.get("left", 0))
            to = v.get("to", "")
            # elbows hang down and a little out; out wide for hands on hips, back for pockets
            pole_dir = -up * 1.0 + out * 0.35 - fwd * 0.15
            if to.startswith("hip"):
                pole_dir = out * 1.0 - fwd * 0.4
            elif to.startswith("pocket") or to == "back":
                pole_dir = -fwd * 0.8 + out * 0.4 - up * 0.3
            elif to in ("head_top", "forehead", "ear_l", "ear_r", "face", "mouth", "chin", "neck"):
                pole_dir = fwd * 1.0 + out * 0.6 - up * 0.4     # elbow forward and a little out, below the hand
            return Wt, S + _norm(pole_dir) * L1
        side_a = math.radians(_clamp("arm", "side", float(v.get("side", 8)), self.warn))
        front_a = _clamp("arm", "front", float(v.get("front", 4)), self.warn)
        elbow_a = _clamp("arm", "elbow", float(v.get("elbow", 10)), self.warn)
        d = _rot(fwd, math.degrees(side_a) * (1 if side == "l" else -1) * SIDE_SIGN) @ _rot(left, -front_a * FRONT_SIGN) @ (-up)
        d = _norm(d)
        E = S + d * L1
        b = fwd - d * (d @ fwd)
        if np.linalg.norm(b) < 0.3:
            b = up - d * (d @ up)
        b = _norm(b)
        tw = _clamp("arm", "twist", float(v.get("twist", 0)), self.warn)
        if tw:   # turn the elbow bend from forward toward up (or toward out if it already bends up)
            p = up - d * (d @ up) - b * (b @ up)
            if np.linalg.norm(p) < 0.3:
                p = out - d * (d @ out) - b * (b @ out)
            p = _norm(p)
            b = _norm(math.cos(math.radians(tw)) * b + math.sin(math.radians(tw)) * p)
        ea = math.radians(elbow_a)
        u = math.cos(ea) * d + math.sin(ea) * b
        return E + _norm(u) * L2, E
