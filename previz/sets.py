"""Ready-made grey-box sets. Coordinates are Blender world metres: x right, y away from the
default camera (which sits at -y looking +y), z up. Marks are good places to stand."""

SETS = {
    "empty": dict(desc="Just a big flat floor. Build your own with set.add boxes/cylinders.",
                  marks={"center": [0, 0]}, size="60 x 60 m"),
    "bedroom": dict(desc="Small bedroom: back wall with window, bed left, nightstand and lamp, mirror, rug, plant.",
                    marks={"center": [0, 0], "bed": [-1.2, 0.6], "window": [1.3, 1.6], "mirror": [-1.7, -0.2]},
                    size="about 5 x 5 m, back wall at y=2.2"),
    "studio": dict(desc="Photo studio: white cyclorama wall, two softbox lights on stands, apple box.",
                   marks={"center": [0, 0], "apple_box": [0.9, 0.6]}, size="6 m wide, wall at y=2.5"),
    "street": dict(desc="Simple street corner: two building fronts, a door, curb, lamp post, bench.",
                   marks={"sidewalk": [0, 0], "door": [-1.6, 2.0], "bench": [-1.4, 1.2], "curb": [2.0, 0]},
                   size="about 8 x 12 m"),
    "milan": dict(desc=("Long Milan shopping street from y=-14 to y=+8: arcade with columns and shop windows on the left "
                        "(x about -1.75 to -3), sidewalk around x=0, cafe tables with umbrellas at x=1 (y=-9, -6.2, -3.4, 4.6), "
                        "lamp posts at x=1.4 (y=-11.5, -4.8, 1, 6.5), curb x=1.55, road x=1.6 to 4.2, parked scooter (2, -1.4), "
                        "buildings across the road at x=6.2, street closed by buildings at y=9 to 10."),
                  marks={"sidewalk": [0, 0], "arcade": [-1.3, 0], "road": [2.9, 0], "road_far": [3.4, 6.5],
                         "cafe": [0.6, 4.6], "camera_in_road": [2.2, -5.0], "camera_on_sidewalk": [0.2, -5.0]},
                  size="14 x 26 m",
                  objects="facade_0..5, shop_0..5, sign_0..5, col_0..5, arcade_roof, table_0..3, tleg_0..3, chair_a0..3, "
                          "chair_b0..3, umb_pole_0..3, umb_0..3, lamp_0..3, lamp_head_0..3, scooter, far_facade_0..4, "
                          "balcony_0..4, tram_wire, end_l, end_r, road, curb_r, floor"),
    "dojo": dict(desc="Karate dojo: wood floor, tall windows on the left wall, shrine board and banners on the back wall, "
                      "weapon rack, three heavy bags on the right, ceiling beams, bench.",
                 marks={"center": [0, 0], "back": [0, 3.0], "bags": [3.0, -1.0]}, size="10 x 16 m, back wall y=4.2"),
}
