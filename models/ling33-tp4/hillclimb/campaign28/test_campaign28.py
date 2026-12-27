#!/usr/bin/env python3
"""Offline tests for the campaign28 runner, harness helpers and summarizer. No network, no GPU."""
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load(name, argv):
    old, sys.argv = sys.argv, argv
    try:
        spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        sys.argv = old


R = load("runner28", ["runner28.py"])
S = load("summarize28", ["summarize28.py"])
B = load("bench28", ["bench28.py", "test", "/nonexistent"])


class Restore(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        R.RUN = Path(self.tmp.name)
        self.calls = []
        R.run = lambda r, cmd, t=90: (self.calls.append((r, cmd)), "active")[1]
        R.smoke = lambda *a: self.calls.append(("smoke", a))
        R.time.sleep = lambda s: None

    def tearDown(self):
        self.tmp.cleanup()

    def test_abort_before_isolation_touches_nothing(self):
        R.restore()
        self.assertEqual(self.calls, [])

    def test_alias_only_recovery_leaves_containers(self):
        (R.RUN / "isolated").touch()
        (R.RUN / "original.json").write_text(json.dumps(["a", "b", "c", "d"]))
        R.state = lambda r: ["x" * 12, R.BASE_ARM, "running"]
        R.restore()
        self.assertFalse(any("docker stop" in str(c) for c in self.calls))
        self.assertTrue(any("systemctl --user start" in str(c) for c in self.calls))
        self.assertTrue((R.RUN / "restored").exists())
        n = len(self.calls)
        R.restore()
        self.assertEqual(len(self.calls), n, "restore must be idempotent")

    def test_swapped_recovery_stops_all_then_starts_originals_workers_first(self):
        ids = [c * 20 for c in "abcd"]
        (R.RUN / "isolated").touch()
        (R.RUN / "swapping").touch()
        (R.RUN / "original.json").write_text(json.dumps(ids))
        started = lambda r: any(q == r and "docker start" in str(c) for q, c in self.calls)
        R.state = lambda r: [ids[r], R.BASE_ARM, "running"] if started(r) else []
        R.wait_free = lambda: None
        R.ready = lambda arm, minutes=30: True
        R.restore()
        stops = [i for i, (_, c) in enumerate(self.calls) if isinstance(c, str) and c.startswith("docker stop")]
        starts = [(i, r) for i, (r, c) in enumerate(self.calls) if isinstance(c, str) and "docker start" in c]
        self.assertEqual(len(stops), 4)
        self.assertLess(max(stops), min(i for i, _ in starts))
        self.assertEqual([r for _, r in starts], [1, 2, 3, 0])


class Harness(unittest.TestCase):
    def test_needles_are_distinct_and_in_the_document(self):
        B.count = lambda messages: len(messages[0]["content"].split())
        B.PER[0] = None
        doc, vals = B.needle_doc(5000, "salt")
        self.assertEqual(len(set(vals.values())), 3)
        self.assertTrue(all(v in doc for v in vals.values()))
        self.assertTrue(doc.startswith("Session salt."))

    def test_delta_of_missing_counter_is_zero(self):
        self.assertEqual(B.delta({}, {}, "vllm:x"), 0.0)


class Summary(unittest.TestCase):
    def test_decode_accept_length_and_positions(self):
        rows = [{"cat": c, "tps": 50.0, "drafts": 10, "accepted": 20, "accepted_pos": [8, 6, 4, 2, 0], "dec_s": 2.0}
                for c in ("code", "json", "math", "prose")]
        out = S.decode(rows)
        self.assertEqual(out["mean_tps"], 50.0)
        self.assertEqual(out["categories"]["code"]["accept_len"], 3.0)
        self.assertEqual(out["categories"]["code"]["pos_accept"], [0.8, 0.6, 0.4, 0.2, 0.0])
        self.assertEqual(out["categories"]["code"]["rounds_per_s"], 5.0)


if __name__ == "__main__":
    unittest.main()
