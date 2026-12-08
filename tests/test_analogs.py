"""Historical analogs only use past periods whose next 12 months are fully known."""
from __future__ import annotations

import unittest
from datetime import date

from copperlab import config as C
from copperlab import dekad as K
from copperlab.analogs import K_ANALOGS, MIN_GAP, find
from copperlab.data import copper_dekads
from copperlab.features import own_features


class TestAnalogs(unittest.TestCase):
    def test_analogs_are_fully_known_and_distinct(self):
        cu = copper_dekads(date(2026, 11, 10))
        origin = int(cu.index[-1])
        paths, info = find(cu, own_features(cu), origin)
        starts = [K.make(*map(int, s.split("-"))) for s in info["analog_start"]]
        self.assertEqual(len(starts), K_ANALOGS)
        for s in starts:
            self.assertLessEqual(s + max(C.HORIZONS), origin)
        for i, a in enumerate(starts):
            for b in starts[i + 1:]:
                self.assertGreaterEqual(abs(a - b), MIN_GAP)
        self.assertEqual(len(paths), K_ANALOGS * len(C.HORIZONS))
        p0 = float(cu.loc[origin, "price"])
        first = paths[paths["horizon_dekads"] == 1]
        self.assertTrue(((first["usd_t"] / p0 - 1).abs() < 0.3).all())


if __name__ == "__main__":
    unittest.main()
