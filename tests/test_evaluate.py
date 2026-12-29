"""Check the Plus protocol independently of MuJoCo, CUDA and the Hub."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

from plus_eval import evaluate as plus, prepare


class Sim:
    def __init__(self, hit=None):
        self.hit = hit
        self.sim = NS(data=NS(time=0., qpos=np.zeros(2)))
        self.steps = 0
        self.closed = False
        self.language_instruction = "place the soup in the basket"
        a = np.arange(256*256*3, dtype=np.uint8).reshape(256, 256, 3)
        self.obs = dict(zip(plus.CAMERAS, [a, a[:, ::-1]]))

    def reset(self):
        self.steps = 0

    def seed(self, s):
        self.s = s

    def set_init_state(self, state):
        self.initial = state

    def step(self, action):
        self.steps += 1
        self.sim.data.time += .05
        return self.obs, 1., self.steps == plus.SETTLE + (self.hit or 10000), {}

    def close(self):
        self.closed = True


class TestPlus(unittest.TestCase):
    def test_virtual_name_first_state_and_physical_hit(self):
        env = Sim(5)
        name = "basket_view_0_0_100_0_0_initstate_1"
        task = NS(name=name, problem_folder="libero_10", bddl_file=name+".bddl", language="view metadata")
        suite = NS(get_task=lambda i: task, get_task_init_states=lambda i: [[3., 4.], [5., 6.]])
        row = dict(id=2, name=name, category="Robot Initial States", difficulty_level=1)

        def factory(**kw):
            self.assertEqual(kw["bddl_file_name"], "/tasks/libero_10/"+task.bddl_file)
            return env

        rec = plus.run_case(suite, row, 1, "/tasks", factory, plus.smoke_action,
                            seed=13, prompt="env", horizon=24, device=0)
        self.assertTrue(env.closed and rec["success"])
        self.assertEqual(rec["instruction"], env.language_instruction)
        self.assertEqual((rec["steps"], env.s), (5, 13))
        np.testing.assert_array_equal(env.initial, [3., 4.])

    def test_timeout_and_invalid_actions(self):
        res = plus.rollout(Sim(), np.zeros(1), "test", 12, plus.smoke_action, 480)
        self.assertFalse(res["success"])  # A positive numeric reward alone is insufficient.
        self.assertEqual(res["steps"], 480)
        for actions in [np.zeros((8,7)), np.full((12,7), np.nan)]:
            with self.assertRaises(ValueError):
                plus.rollout(Sim(), np.zeros(1), "test", 12, lambda *args: actions, 24)

    def test_denominators(self):
        rows = [dict(index=i, category=c, success=i == 2)
                for i,c in enumerate(["A","A","B"])]
        self.assertEqual(plus.summarize(rows, False)["success_rate"], 1/3)
        self.assertNotIn("success_rate", plus.summarize(rows, True))
        self.assertEqual(plus.summarize(rows, False)["by_category"]["B"]["success_rate"], 1.)
        self.assertEqual(plus.selection(None), list(range(2519)))
        for bad in [[0,0], [-1], [2519], []]:
            with self.assertRaises(ValueError):
                plus.selection(bad)

    def test_catalog_order(self):
        with TemporaryDirectory() as temp:
            f = Path(temp)/"map.json"
            rows = [dict(id=i+1, name=str(i), category=c) for i,c in enumerate(sorted(plus.CATEGORIES))]
            f.write_text(json.dumps({"libero_10":rows}))
            names = [r["name"] for r in rows]
            suite = NS(get_num_tasks=lambda: len(rows), get_task_names=lambda: names)
            with patch.object(plus, "COUNT", len(rows)), patch.object(
                    plus, "CATALOG_SHA", sha256(f.read_bytes()).hexdigest()):
                self.assertEqual(plus.catalog(f, suite), rows)
                names.reverse()
                with self.assertRaises(ValueError):
                    plus.catalog(f, suite)

    def test_archive(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            archive = root / "assets.zip"
            with ZipFile(archive, "w") as z:
                z.writestr("scenes/base.xml", "<mujoco/>")
                z.writestr("scenes/unrelated.py", "skip")
                z.writestr("../other.xml", "outside")
            with patch.object(prepare, "ASSET_SHA", prepare.digest(archive)):
                with self.assertRaises(ValueError):
                    prepare.extract(archive, root / "assets")
                self.assertTrue((root/"assets/scenes/base.xml").exists())
                self.assertFalse((root/"assets/scenes/unrelated.py").exists())
                self.assertFalse((root/"other.xml").exists())
