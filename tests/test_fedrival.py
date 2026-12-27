import tempfile
import unittest
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from fedrival.drift import residuals
from fedrival.evidence import build_bank, retrieve, unit, interaction
from fedrival.fusion import Model, aggregate, fit, head, score
from fedrival.pipeline import encode, metrics, read
from fedrival.protocol import Image
from fedrival.summary import scores, pilot


class EvidenceTests(unittest.TestCase):
    def test_reference_exclusion_and_direct_formula(self):
        rng = np.random.default_rng(9)
        x = unit(rng.normal(size=(28, 9))).astype("f")
        y = np.arange(len(x)) % 6
        # Entries 0 and 6 collapse. Entry 1 is the same group in another class.
        groups = np.arange(len(x))
        groups[[1, 6]] = 0
        b = build_bank(x, y, groups, 7)
        self.assertEqual(len(b.vectors), 27)
        self.assertEqual(b.counts[6], 0)
        for j, v in enumerate(b.vectors):
            by_class = {}
            for lab in range(6):
                mask = (b.labels == lab) & (b.groups != b.groups[j])
                by_class[lab] = np.sort(b.vectors[mask] @ v)[-3:].mean()
            a = by_class.pop(b.labels[j])
            r = max(by_class.values())
            self.assertAlmostEqual(b.rivals[j], r, places=5)
            self.assertAlmostEqual(b.margins[j], a - r, places=5)
        f, c = retrieve(x[:3], np.tile([5, 4, 4, 1, 2, 0, 6], (3, 1)), b)
        np.testing.assert_array_equal(c[0], [6, 0, 1, 2, 4])
        self.assertFalse(f[:, 0, 6:].any())
        self.assertFalse(f[:, :, [7, 10, 12, 13, 14, 15, 17, 19]].any())
        for j in range(1, 5):
            idx = np.where(b.labels == c[0, j])[0]
            ix = idx[np.argsort(-(b.vectors[idx] @ x[0]))[:3]]
            self.assertAlmostEqual(f[0, j, 16], b.margins[ix].mean(), places=5)
            self.assertAlmostEqual(f[0, j, 18], (b.vectors[ix] @ x[0] - b.rivals[ix]).mean(), places=5)

    def test_sparse_classes_and_constant_logits(self):
        b = build_bank(np.eye(5), range(5), range(5), 5)
        f, c = retrieve(np.eye(5), np.ones((5, 5)), b)
        self.assertFalse(b.eligible.any())
        self.assertFalse(f[:, :, 16:].any())
        np.testing.assert_allclose(f[:, :, 5], .2)
        np.testing.assert_array_equal(c[0], np.arange(5))

    def test_group_leakage_and_order(self):
        a = Image("a", "client", 0, 13, "A1")
        b = Image("b", "client", 1, 13, "A2")
        with self.assertRaisesRegex(ValueError, "share"):
            encode([a], None, [b], None, None, ["client"], "cpu")
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "x.npz"
            np.savez(path, paths=["b", "a"], x=np.eye(2))
            with self.assertRaisesRegex(ValueError, "order"):
                read(path, [a, b])

    def test_drift_is_an_interaction(self):
        additive = np.add.outer([1, 2], [2, 3, 4])
        np.testing.assert_allclose(interaction(additive), 0)
        counts = np.full((2, 2, 3), 4)
        counts[1, 1, 0] = 3
        grid = np.stack([additive, additive]).astype(float)
        grid[:, 0, 2] += 1
        ids, h = residuals([(grid, counts)])
        np.testing.assert_array_equal(ids, [1, 2])
        np.testing.assert_allclose(h.mean(1), 0)
        np.testing.assert_allclose(h.mean(2), 0)
        self.assertLess(h[0, 0, 1] * h[0, 1, 1], 0)


class TrainingTests(unittest.TestCase):
    def test_bound_and_message_contract(self):
        m = head(1)
        self.assertEqual(sum(p.numel() for p in m.parameters()), 705)
        x = torch.randn(11, 5, 20)
        gap = torch.tensor([[0., -2., -3., -4., -5.]]).expand(11, -1)
        s, r = score(m, x, gap)
        self.assertTrue(torch.equal(s, 3 * gap))
        torch.nn.init.normal_(m[2].weight, std=20.)
        s, _ = score(m, x, gap)
        self.assertFalse(s.argmax(1).any())
        with self.assertRaises(ValueError):
            aggregate([torch.zeros(706)])
        self.assertTrue(torch.equal(aggregate([torch.zeros(705), torch.ones(705)]),
                                    torch.full((705,), .5)))

    def test_training_normalization_serialization_and_cpu_agreement(self):
        rng = np.random.default_rng(1)
        data = []
        for n in (12, 24):
            f = rng.normal(size=(n, 5, 20)).astype("f")
            f[:, :, 12:16] = 0
            y = np.arange(n) % 6
            f[y == 5, :, 0] += 9
            data.append((f, np.tile(np.arange(5), (n, 1)), y))
        models = fit(data, 1, rounds=3)
        for key in models[0].weights:
            np.testing.assert_array_equal(models[0].weights[key], models[1].weights[key])
        self.assertTrue(models[0].weights["w2"].any())
        for model, (features, _, _) in zip(models, data):
            self.assertAlmostEqual(model.mean[0], features[:, :, 0].mean(), places=5)
            self.assertTrue(np.all(model.scale >= .01))
            with tempfile.TemporaryDirectory() as d:
                file = Path(d) / "private.npz"
                model.save(file)
                pred = Model.load(file).predict(features)
                m = head(1)
                for p, a in zip(m.parameters(), model.weights.values()):
                    p.data.copy_(torch.from_numpy(a))
                x = torch.from_numpy((features - model.mean) / model.scale)
                expected, _ = score(m, x, torch.from_numpy(features[:, :, 1]))
                np.testing.assert_allclose(pred, expected.detach().numpy(), atol=2e-6)

    def test_metrics_include_missed_labels(self):
        acc, f1 = metrics(np.array([1, 2, 2]), np.array([1, 0, 2]))
        self.assertAlmostEqual(acc, 200 / 3)
        self.assertAlmostEqual(f1, 100 * (1 + 2/3) / 2)

    def test_released_measurements(self):
        means = scores()["Overall"]
        self.assertAlmostEqual(mean(means["FedRival"]), 92.857461, places=5)
        self.assertAlmostEqual(mean(means["FedRival"]) - mean(means["pFedMMA"]), .484273, places=5)
        np.testing.assert_allclose(pilot(), [.729230, -.463009], atol=1e-6)


if __name__ == "__main__":
    unittest.main()
