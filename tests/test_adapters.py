"""Contract tests that run without importing the six host frameworks."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from unidub.data import load
from unidub.expressions import group

ROOT = Path(__file__).resolve().parents[1]


class TestAdapters(unittest.TestCase):
    def test_gagent_labels_are_separate(self):
        sample = dict(
            image_id="00001",
            sample_id="1",
            text="the storage tank on the right",
            candidates=[
                dict(box_xyxy=[60, 20, 80, 40], score=0.8, extra=dict(name="storage tank"))
            ],
            image_size=[100, 100],
            gt_box_xyxy=[60, 20, 80, 40],
            class_name="storage tank",
        )
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)
            other = dict(sample, gt_box_xyxy=[5, 10, 30, 40], class_name="ship", sample_id="2")
            source = p / "cases.jsonl"
            source.write_text(json.dumps(sample) + "\n" + json.dumps(other) + "\n", encoding="utf8")
            subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "adapters/gagent/export.py"),
                    str(source),
                    str(p / "rows.npz"),
                ],
                check=True,
            )
            data, images = load(p / "rows.npz", "gagent", "cpu", groups=True)
            self.assertEqual(list(images), ["00001", "00001"])
            self.assertFalse(np.array_equal(*data["iou"].numpy()))
            for key, arr in data.items():
                if key != "iou":
                    np.testing.assert_equal(*arr.numpy())
            self.assertEqual(data["unit_feat"].shape, (2, 10, 27))

    def test_piza_native_pool(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)
            geom = np.full((1, 12, 4), 0.2, np.float32)
            score = np.arange(12, dtype=np.float32)[None]
            np.savez(
                p / "pool.npz",
                unit_score=score,
                unit_geom=geom,
                unit_valid=score < 11,
                unit_feat=np.repeat(score[..., None], 256, axis=-1),
                text_feat=np.ones((1, 256)),
                gt_geom=geom[:, 0],
                meta_json=[json.dumps(dict(file_name="00042.jpg"))],
            )
            subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "adapters/piza/topk.py"),
                    "--in-npz",
                    str(p / "pool.npz"),
                    "--out-npz",
                    str(p / "rows.npz"),
                ],
                check=True,
                stdout=subprocess.PIPE,
            )
            data, images = load(p / "rows.npz", "piza", "cpu", groups=True)
            self.assertEqual(images[0], "00042")
            np.testing.assert_equal(data["unit_score"].numpy()[0], np.arange(10, 0, -1))
            np.testing.assert_equal(data["unit_feat"].numpy()[0, :, 0], np.arange(10, 0, -1))

    def test_spatial_groups(self):
        self.assertEqual(group("the ship to the left of the bridge"), "explicit_relation")
        self.assertEqual(group("the ship on the left"), "absolute_position")
        self.assertEqual(group("a ship"), "other")

    def test_image_splits(self):
        groups = [
            (ROOT / "splits" / (s + ".txt")).read_text().splitlines()
            for s in ("train", "val", "test")
        ]
        self.assertEqual(list(map(len, groups)), [12340, 1690, 3372])
        self.assertEqual(len(set().union(*groups)), sum(map(len, groups)))
