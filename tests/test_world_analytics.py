from collections import Counter

import numpy as np

from turnstile.analytics.counting import DoorCounter, ZoneDwell
from turnstile.analytics.fusion import Fusion
from turnstile.analytics.tracker import CameraTracker, LocalTrack
from turnstile.world.geometry import Camera, point_in_polygon, segments_cross
from turnstile.world.layout import mall_atrium
from turnstile.world.sensors import Detection


def test_floor_homography_round_trip():
    cam = Camera("c", 10.0, 0.5, 3.5, 90, 30)
    pts = np.array([[10.0, 6.0], [8.0, 10.0], [13.0, 12.0]])
    px, z = cam.project(np.column_stack([pts, np.zeros(3)]))
    assert (z > 0).all()
    assert np.allclose(cam.image_to_floor(px), pts, atol=1e-6)


def test_camera_sees_in_front_not_behind():
    cam = Camera("c", 10.0, 5.0, 3.5, 90, 30)  # looking north
    vis = cam.sees_floor(np.array([[10.0, 12.0], [10.0, 1.0]]))
    assert vis.tolist() == [True, False]


def test_geometry_helpers():
    assert segments_cross(np.array([0, -1.0]), np.array([0, 1.0]), np.array([-1, 0.0]), np.array([1, 0.0]))
    assert not segments_cross(np.array([2, -1.0]), np.array([2, 1.0]), np.array([-1, 0.0]), np.array([1, 0.0]))
    sq = np.array([[0, 0], [2, 0], [2, 2], [0, 2.0]])
    assert point_in_polygon(np.array([[1, 1.0], [3, 1.0]]), sq).tolist() == [True, False]


def test_door_counter_counts_once_despite_dithering():
    door = mall_atrium().doors[0]  # north, inward = -y, line at y = 22.5
    dc = DoorCounter([door])
    x = 20.0
    path = [24.0, 23.8, 22.6, 22.4, 22.6, 22.3, 22.5, 21.2, 20.0]  # outside -> dithers on the line -> inside
    for y in path:
        dc.update([("p1", np.array([x, y]))])
    ins, outs = dc.take()
    assert ins == {"north": 1} and outs == {}


def test_door_counter_ignores_crossing_outside_doorway():
    door = mall_atrium().doors[0]
    dc = DoorCounter([door])
    for y in (24.0, 20.0):
        dc.update([("p1", np.array([5.0, y]))])  # far from the door span
    assert dc.take() == ({}, {})


def test_zone_dwell():
    zd = ZoneDwell(np.array([[0, 0], [2, 0], [2, 2], [0, 2.0]]), grace_s=1.0, min_visit_s=5.0)
    for t in range(0, 20):
        inside = 2 <= t <= 12
        zd.update(float(t), ["a"], np.array([[1.0, 1.0] if inside else [5.0, 5.0]]))
    assert zd.take() == [10.0]


def _det(cam: Camera, xy, emb, gt):
    foot, _ = cam.project(np.array([[*xy, 0.0]]))
    head, _ = cam.project(np.array([[*xy, 1.7]]))
    h = foot[0, 1] - head[0, 1]
    return Detection(cam.name, np.array([foot[0, 0] - 0.2 * h, head[0, 1], foot[0, 0] + 0.2 * h, foot[0, 1]]), 0.9, emb, gt)


def test_tracker_follows_a_walker():
    cam = Camera("c", 10.0, 0.5, 3.5, 90, 30)
    tr = CameraTracker(cam, dt=0.2)
    emb = np.ones(32) / np.sqrt(32)
    out = []
    for k in range(25):
        out = tr.step([_det(cam, (10.0, 5.0 + 0.25 * k), emb, 7)])
    assert len(out) == 1
    assert abs(out[0].pos[1] - (5.0 + 0.25 * 24)) < 0.5
    assert tr.confirmed_total == 1


def _lt(cam, lid, pos, emb):
    return LocalTrack(cam, lid, np.array([*pos, 0.0, 0.0]), np.eye(4), emb, hits=3, confirmed=True, gt=Counter())


def test_simultaneous_births_in_two_cameras_are_one_person():
    rng = np.random.default_rng(0)
    e = rng.normal(size=32)
    e /= np.linalg.norm(e)
    for mode in ("position", "reid"):
        fu = Fusion(mode)
        g = fu.step(0.0, [_lt("cam01", 1, (20.0, 23.0), e), _lt("cam09", 4, (20.3, 23.1), e)])
        assert len(g) == 1, mode


def test_two_people_side_by_side_in_one_camera_stay_two():
    rng = np.random.default_rng(1)
    a, b = rng.normal(size=32), rng.normal(size=32)
    fu = Fusion("reid")
    for t in range(20):
        g = fu.step(t * 0.2, [_lt("cam04", 1, (20.0, 3.0), a / np.linalg.norm(a)), _lt("cam04", 2, (20.0, 3.6), b / np.linalg.norm(b))])
    assert len(g) == 2


def test_reid_relinks_across_a_blind_spot_and_rejects_a_stranger():
    rng = np.random.default_rng(2)
    e, other = rng.normal(size=32), rng.normal(size=32)
    e, other = e / np.linalg.norm(e), other / np.linalg.norm(other)

    fu = Fusion("reid")
    first = fu.step(0.0, [_lt("cam07", 1, (10.0, 8.0), e)])[0].gid
    # 30 s later the same person appears 12 m away in another camera
    assert fu.step(30.0, [_lt("cam08", 9, (22.0, 8.0), e)])[0].gid == first

    fu = Fusion("reid")
    first = fu.step(0.0, [_lt("cam07", 1, (10.0, 8.0), e)])[0].gid
    assert fu.step(30.0, [_lt("cam08", 9, (22.0, 8.0), other)])[0].gid != first


def test_position_only_does_not_bridge_long_gaps():
    e = np.ones(32) / np.sqrt(32)
    fu = Fusion("position")
    first = fu.step(0.0, [_lt("cam07", 1, (10.0, 8.0), e)])[0].gid
    assert fu.step(30.0, [_lt("cam08", 9, (22.0, 8.0), e)])[0].gid != first


def test_two_cameras_joining_an_existing_identity_in_one_tick_both_bind():
    # cam01 has been tracking someone; in the same tick cam09 and cam05 pick them up too.
    # A single one-to-one assignment lets only one bind, and the other mints a duplicate.
    rng = np.random.default_rng(3)
    e = rng.normal(size=32)
    e /= np.linalg.norm(e)
    fu = Fusion("reid")
    for k in range(5):
        fu.step(k * 0.2, [_lt("cam01", 1, (20.0, 23.0 - 0.2 * k), e)])
    g = fu.step(1.0, [_lt("cam01", 1, (20.0, 22.0), e), _lt("cam09", 7, (20.1, 22.1), e), _lt("cam05", 3, (19.9, 21.9), e)])
    assert len(g) == 1 and g[0].cams == {"cam01", "cam09", "cam05"}
