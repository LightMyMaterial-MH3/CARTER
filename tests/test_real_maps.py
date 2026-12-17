"""Grouping, panels and twin scans of the real-data experiment (no map files needed)."""

import hashlib
from pathlib import Path

import numpy as np

from carter.data.real_maps import (
    RealMap,
    assign_panels,
    group_maps,
    read_map_list,
    similarity,
    thumbnail,
    upstream_key,
    write_map_list,
)
from carter.data.simulation import external_specs


def _surface(seed: int, size: int = 128) -> np.ndarray:
    return np.random.default_rng(seed).normal(size=(size, size))


def _map(source: str, path: str, family: str = "lab") -> RealMap:
    return RealMap(source, path, family, hashlib.sha256(path.encode()).hexdigest()[:16])


def test_thumbnail_is_centred_and_normalised():
    small = thumbnail(_surface(0), size=16)
    assert small.shape == (16, 16)
    assert abs(small.mean()) < 1e-12
    assert abs(np.linalg.norm(small) - 1) < 1e-12


def test_similarity_sees_through_mirrors():
    first = thumbnail(_surface(1), size=16)
    mirrored = first[::-1, ::-1].copy()
    other = thumbnail(_surface(2), size=16)
    scores = similarity(np.stack([first]), np.stack([mirrored, other]))
    assert scores[0, 0] > 0.999
    assert scores[0, 1] < 0.5


def test_groups_join_copies_frames_and_records():
    surfaces = [_surface(s) for s in (1, 1, 2, 3, 4, 5)]
    surfaces[1] = surfaces[1][:, ::-1]
    surfaces[3] = 0.55 * surfaces[2] + 0.45 * surfaces[3]  # like the next frame, not a copy
    maps = [
        _map("afMLevel", "a/scan_010.tif"),
        _map("afMLevel", "b/other_name.tif"),
        _map("afMLevel", "movie/frame_7.tif"),
        _map("afMLevel", "movie/frame_8.tif"),
        _map("AFMDB", "rec1/x.spm", family="rec1"),
        _map("AFMDB", "rec1/y.spm", family="rec1"),
    ]
    thumbs = np.stack([thumbnail(s, size=16) for s in surfaces])
    groups = group_maps(maps, thumbs)
    assert groups[0] == groups[1]
    assert similarity(thumbs[2:3], thumbs[3:4])[0, 0] < 0.85
    assert groups[2] == groups[3]
    assert groups[4] == groups[5]
    assert len(set(groups.tolist())) == 3


def test_panels_are_disjoint_whole_groups_and_nested_subsets():
    maps = [_map("afMLevel", f"m/{i:03d}.tif") for i in range(40)]
    groups = np.array([i - i % 2 for i in range(40)])
    excluded = np.zeros(40, bool)
    excluded[[4]] = True
    settings = {
        "salt": "test",
        "panels": {
            "other": {
                "rule": {"source": "afMLevel"},
                "locked": 6,
                "select": 6,
                "dev_cal": 4,
                "train_subsets": [6, 12],
            }
        },
    }
    lists = assign_panels(maps, groups, excluded, settings)
    names = ("locked_other", "select_other", "dev_cal_other", "train_other")
    panels = [set(lists[name]) for name in names]
    assert sum(len(p) for p in panels) == len(set().union(*panels)) == 38
    assert 4 not in set().union(*panels) and 5 not in set().union(*panels)
    for members in panels:
        assert all(i + 1 in members for i in members if i % 2 == 0)
    assert len(lists["locked_other"]) == 6
    assert set(lists["train_other_6"]) <= set(lists["train_other_12"]) <= panels[3]


def test_map_lists_round_trip_and_read_old_lines(tmp_path: Path):
    maps = [_map("SimuScan", "data/real/a b.png"), _map("AFMDB", "data/real/r/c.spm")]
    write_map_list(tmp_path / "list.txt", maps, [0, 1], np.array([0, 0]))
    entries = read_map_list(tmp_path / "list.txt")
    assert entries == [
        ("SimuScan", "data/real/a b.png", maps[0].image_id),
        ("AFMDB", "data/real/r/c.spm", maps[0].image_id),
    ]
    (tmp_path / "old.txt").write_text("afMLevel data/real/x y.tiff\n")
    assert read_map_list(tmp_path / "old.txt") == [("afMLevel", "data/real/x y.tiff", None)]


def test_upstream_key_reads_afmlevel_names():
    assert upstream_key("data/real/afmlevel/train_levelled/train_0276.tif") == ("train", 276)
    assert upstream_key("data/real/afmlevel/test_levelled/test_image_0012.tiff") == ("test", 12)
    assert upstream_key("data/real/afmdb/rec/scan.spm") is None


def test_twins_differ_only_in_the_tip(tmp_path: Path):
    files = []
    for i in range(5):
        file = tmp_path / f"map_{i}.png"
        file.write_bytes(bytes([i]) * 64)
        files.append(file)
    listing = tmp_path / "maps.txt"
    listing.write_text("".join(f"SimuScan\t{f}\tg{i}\n" for i, f in enumerate(files)))
    recipe = {"plan": "external", "maps": str(listing), "base_seed": 7, "twins": True}
    specs = external_specs(recipe)
    assert len(specs) == 10
    shared = ("scene", "transforms", "pixel_size_nm", "surface_seed", "tip_seed", "seed")
    for clean, damaged in zip(specs[0::2], specs[1::2], strict=True):
        assert clean["degradation_class"] == 0 and damaged["degradation_class"] > 0
        assert all(clean[key] == damaged[key] for key in shared)
    assert [s["degradation_class"] for s in specs[1::2]] == [1, 2, 3, 4, 1]
    assert len({s["seed"] for s in specs}) == 5
