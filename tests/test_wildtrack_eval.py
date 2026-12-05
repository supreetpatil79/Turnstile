"""scripts/wildtrack_eval.py on a synthetic WILDTRACK-shaped scene: the ground grid, the calibration geometry
and the tracking-and-fusion chain, checked without the dataset."""

import numpy as np

from scripts.wildtrack_eval import (
    View,
    calibration_check,
    gt_boxes,
    in_area,
    iou,
    matches,
    position_to_floor,
    run_chain,
)

K = np.array([[1000.0, 0, 960], [0, 1000, 540], [0, 0, 1]])
HEIGHT_CM = 170.0


def look_at(centre_cm, target_cm) -> tuple[np.ndarray, np.ndarray]:
    """OpenCV-convention extrinsics (x right, y down, z forward) for a camera at centre looking at target."""
    c, f = np.asarray(centre_cm, float), np.asarray(target_cm, float) - np.asarray(centre_cm, float)
    f /= np.linalg.norm(f)
    r = np.cross(f, [0.0, 0.0, 1.0])
    r /= np.linalg.norm(r)
    R = np.stack([r, np.cross(f, r), f])
    return R, -R @ c


def views() -> list[View]:
    cams = [((0, -1500, 600), (300, 900, 0)), ((1200, 3500, 600), (300, 900, 0))]
    return [View(f"cam{i}", K, *look_at(c, t)) for i, (c, t) in enumerate(cams)]


def project(v: View, xyz_cm) -> np.ndarray:
    h = v.K @ (v.R @ np.asarray(xyz_cm, float) + v.t)
    return h[:2] / h[2]


def pid(ix: int, iy: int) -> int:
    return ix + 480 * iy


def scene(vs: list[View], n_frames: int = 30) -> dict[int, list[dict]]:
    """Three people walking along x at 0.5 m/s (10 grid cells a frame at 2 fps), 7.5 m apart, every one boxed
    in every view as WILDTRACK annotates them: feet at the bottom centre of the box."""
    gt: dict[int, list[dict]] = {}
    for f in range(n_frames):
        people = []
        for k, iy in enumerate((400, 700, 1000)):
            p = pid(40 + 10 * f, iy)
            foot_cm = np.append(position_to_floor(p) * 100, 0.0)
            boxes = []
            for v in vs:
                (u, vf), (_, vh) = project(v, foot_cm), project(v, foot_cm + np.array([0.0, 0.0, HEIGHT_CM]))
                w = 0.4 * (vf - vh)
                boxes.append({"xmin": u - w / 2, "ymin": vh, "xmax": u + w / 2, "ymax": vf})
            people.append({"personID": k, "positionID": p, "views": boxes})
        gt[5 * f] = people
    return gt


def test_grid_positions_follow_the_wildtrack_convention():
    # 480 x 1440 cells of 2.5 cm from (-300, -900) cm, row-major in x
    assert np.allclose(position_to_floor(0), [-3.0, -9.0])
    assert np.allclose(position_to_floor(pid(479, 0)), [8.975, -9.0])
    assert np.allclose(position_to_floor(pid(4, 2)), [-2.9, -8.95])


def test_view_maps_image_to_floor_and_back():
    v = views()[0]
    assert np.allclose(v.position, [0.0, -15.0])
    xy = np.array([[1.0, 2.0], [-2.5, 20.0], [8.0, 9.0]])
    assert np.allclose(v.image_to_floor(v.floor_to_image(xy)), xy)
    assert np.allclose(v.floor_to_image(xy[:1])[0], project(v, [100.0, 200.0, 0.0]))


def test_iou():
    a = np.array([[0.0, 0, 10, 10]])
    b = np.array([[0.0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]])
    assert np.allclose(iou(a, b), [[1.0, 1 / 3, 0.0]])
    assert iou(a, np.zeros((0, 4))).shape == (1, 0)


def test_boxes_marked_not_visible_are_skipped():
    ann = [
        {"views": [{"xmin": -1, "ymin": -1, "xmax": -1, "ymax": -1}]},
        {"views": [{"xmin": 1, "ymin": 2, "xmax": 3, "ymax": 4}]},
    ]
    assert gt_boxes(ann, 0).tolist() == [[1.0, 2.0, 3.0, 4.0]]


def test_a_right_calibration_puts_annotated_feet_on_their_boxes():
    vs = views()
    assert all(c["median_px"] < 0.01 for c in calibration_check(vs, scene(vs)))


def test_three_people_seen_by_two_cameras_are_fused_into_three():
    vs = views()
    gt = scene(vs)
    oracle = {fr: {c: gt_boxes(gt[fr], c) for c in range(len(vs))} for fr in gt}
    s = run_chain(vs, oracle, gt)
    assert s["people_annotated"] == 3
    assert s["global_ids"] == 3
    assert s["ID_switches"] == 0
    # the tracker confirms a person on their third sighting, so the first two frames are misses: 6 of 90
    assert s["MOTA"] >= 0.93
    assert s["count_per_frame_bias"] <= 0


def test_boxes_match_one_to_one_at_half_overlap():
    g = np.array([[0.0, 0, 10, 10], [100, 100, 110, 110]])
    d = np.array([[0.0, 0, 10, 10], [1, 0, 11, 10], [104, 100, 114, 110]])  # two on the first, a third off
    assert matches(g, d) == 1  # one each at most; IoU of the third is 6/14
    assert matches(g, np.zeros((0, 4))) == 0


def test_the_ground_area_is_wildtracks():
    xy = np.array([[-3.0, -9.0], [8.99, 26.99], [-3.1, 0.0], [0.0, 27.1]])
    assert in_area(xy).tolist() == [True, True, False, False]
