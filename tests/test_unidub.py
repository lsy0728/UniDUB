import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
from tools.synthetic import make
from unidub.data import load, WIDTHS
from unidub.acceptance import cutoff, select, npy, image_fold
from unidub.metrics import metrics
from unidub.training import KEYS
from unidub.engine import train_run, decide, restore, fit_head, evidence, POLICIES
from unidub.model import KINDS, build, objective
from unidub.relation import parameter_count

torch.set_num_threads(2)


class TestUniDUB(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.raw = make(48, 0)
        self.path = self.base / "train.npz"
        np.savez(self.path, **self.raw)
        self.tr, self.images = load(self.path, "gagent", "cpu", groups=True)

    def test_roundtrip_without_labels(self):
        path = self.base / "val.npz"
        row = make(24, 1)
        np.savez(path, **row)
        va, _ = load(path, "gagent", "cpu")
        run = self.base / "run"
        cfg = train_run(
            self.tr,
            va,
            self.images,
            run,
            "gagent",
            "semantic_relation",
            "pair16",
            10,
            [13],
            1,
            0.01,
        )
        self.assertGreater(cfg["oof_disagreements"], 0)
        net, head, cut = restore(run, cfg, 13, "cpu")
        self.assertEqual(head["w"].shape, (16, 3))
        pred = decide(net, va, "pair16", head, cut)
        row.pop("gt_geom")
        np.savez(path, **row)
        test, _ = load(path, "gagent", "cpu", labeled=False)
        other = decide(net, test, "pair16", head, cut)
        for k in pred:
            np.testing.assert_equal(other[k], pred[k])
        r = metrics(
            npy(va["iou"]), pred["native"], pred["challenger"], pred["selected"], row["unit_valid"]
        )
        self.assertLessEqual(r["test_damage_rate"], 0.01)
        self.assertTrue(
            np.array_equal(pred["box"], row["unit_geom"][np.arange(24), pred["selected"]])
        )

    def test_mask_and_permutation(self):
        x = {k: self.tr[k][:5].clone() for k in KEYS}
        x["unit_valid"][0, 1:] = False
        for k in KINDS:
            net = build(k, 27, 835)
            s, a = net(**x, training_outputs=True)
            loss = objective(s, a, self.tr["iou"][:5], x["unit_valid"])
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            y = {name: b if name == "text_feat" else b.flip(1) for name, b in x.items()}
            torch.testing.assert_close(s.flip(1), net(**y), rtol=3e-5, atol=3e-5)
            x2 = {name: b.clone() for name, b in x.items()}
            for name in ("unit_geom", "unit_feat", "unit_score"):
                x2[name][~x["unit_valid"]] = 0.125
            torch.testing.assert_close(net(**x2), s)
            self.assertEqual(int(s.argmax(1)[0]), 0)

    def test_polarity(self):
        tokens = np.stack([self.raw["text_feat"], np.zeros_like(self.raw["text_feat"])], 1)
        for host, mask in [
            ("gdino", [False, True]),
            ("pccf", [True, False]),
            ("mdetr", [True, False]),
        ]:
            np.savez(
                self.path, **dict(self.raw, text_feat=tokens, text_mask=np.tile(mask, (48, 1)))
            )
            d, _ = load(self.path, host, "cpu")
            np.testing.assert_equal(npy(d["text_feat"]), tokens[:, 0])

    def test_ties_and_budget(self):
        h = np.zeros(4, int)
        p = np.ones(4, int)
        s = np.array([3.0, 2.0, 2.0, 1.0])
        y = np.array([1, 1, 2, 1])
        self.assertEqual(cutoff(s, h, p, y, 0.0), 3.0)
        self.assertEqual(cutoff(s, h, p, y, 0.25), 1.0)
        self.assertEqual(cutoff(s, h, h, y, 1.0), float("inf"))
        np.testing.assert_equal(select(s, h, p, 2.0), [1, 1, 1, 0])
        self.assertEqual(set(map(image_fold, self.images)), {0, 1, 2})
        np.testing.assert_equal(
            list(map(image_fold, self.images[::2])), list(map(image_fold, self.images[1::2]))
        )

    def test_one_candidate(self):
        d, _ = load(self.path, "gagent", "cpu", depth=1)
        net = build("semantic_relation", 27, 835)
        r = decide(net, d, "pair16", {}, float("inf"))
        self.assertTrue(np.isfinite(r["evidence"]).all())
        self.assertTrue((r["selected"] == 0).all())

    def test_controls(self):
        x = np.random.default_rng(1).normal(size=(50, 16))
        y = np.arange(50) % 3
        for method in POLICIES:
            hd = fit_head(method, x, y)
            score = evidence(method, hd, x)
            self.assertTrue(np.isfinite(score).all())
        for dim, n in [(27, 319865), (64, 343691), (256, 468227)]:
            self.assertEqual(parameter_count(build("semantic_relation", dim, WIDTHS[dim])), n)

    def test_error_partition(self):
        q = np.array([[0.1, 0.6], [0.7, 0.1], [0.1, 0.1], [0.2, 0.4]])
        h = np.zeros(4, int)
        p = np.ones(4, int)
        r = metrics(q, h, p, p, np.ones_like(q, dtype=bool))
        self.assertEqual(r["accepted_damage"], 1)
        self.assertEqual(r["accepted_rescue"], 1)
        self.assertAlmostEqual(r["final_miou"], 0.3)
        self.assertAlmostEqual(
            r["coverage_error"] + r["nomination_error"] + r["acceptance_error"], 1 - r["final_acc"]
        )
