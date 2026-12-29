"""CPU checks for the policy interface. No simulator or checkpoint download."""
from hashlib import sha256
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from plus_eval import policy

if find_spec("torch"):
    import torch
else:
    torch = None


class FileChecks(unittest.TestCase):
    def test_changed_file(self):
        expected = {"example": (3, sha256(b"abc").hexdigest())}
        with TemporaryDirectory() as tmp, patch.object(policy, "FILES", expected):
            root = Path(tmp).resolve()
            (root / "example").write_bytes(b"abc")
            self.assertEqual(policy.verify_files(root), root)
            (root / "example").write_bytes(b"def")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                policy.verify_files(root)


@unittest.skipIf(torch is None, "PyTorch is required for the policy")
class InferenceChecks(unittest.TestCase):
    def test_inputs_and_episode_rng(self):
        images = np.random.default_rng(42).integers(0, 256, (2, 256, 256, 3), dtype=np.uint8)
        obs = dict(agentview_image=images[0], robot0_eye_in_hand_image=images[1])
        calls = []

        def encode(text, add_bos=False):
            calls.append((text, add_bos))
            return [1, 7] if add_bos else [8]

        def infer(x, rng):
            self.assertFalse(torch.is_grad_enabled())
            for key, pixels in zip(("base_0_rgb", "left_wrist_0_rgb"), images):
                img = Image.fromarray(pixels).transpose(Image.Transpose.ROTATE_180)
                rgb = np.array(img.resize((224, 224), Image.Resampling.BILINEAR))
                expected = torch.from_numpy(rgb[None]).float() / 255 * 2 - 1
                self.assertTrue(torch.equal(x.images[key], expected))
                self.assertTrue(x.image_masks[key].item())
            self.assertFalse(x.images["right_wrist_0_rgb"].any())
            self.assertFalse(x.image_masks["right_wrist_0_rgb"].item())
            self.assertEqual(tuple(x.state.shape), (1, 32))
            self.assertFalse(x.state.any())
            self.assertEqual(x.tokenized_prompt.tolist(), [[1, 7, 8] + [0] * 197])
            self.assertEqual(x.tokenized_prompt_mask.tolist(), [[True] * 3 + [False] * 197])
            return torch.rand(1, 12, 7, generator=rng), {}

        model = SimpleNamespace(_predict_eval=infer)
        draw = policy.LongPolicy(model, SimpleNamespace(encode=encode), SimpleNamespace, "cpu")
        prompt = "  pick_up\nthe cup  "
        first = draw(obs, prompt, 13)
        self.assertEqual((first.shape, first.dtype), ((12, 7), np.float32))
        self.assertFalse(np.array_equal(first, draw(obs, prompt, 13)))
        self.assertEqual(calls, [("pick up the cup", True), ("\n", False)])
        draw.reset()
        np.testing.assert_array_equal(first, draw(obs, prompt, 13))
        self.assertFalse(np.array_equal(first, draw(obs, prompt, 14)))
        with self.assertRaises(ValueError):
            draw(obs, "", 14)
        with self.assertRaises(ValueError):
            draw(dict(obs, agentview_image=images[0, :1]), prompt, 14)
        model._predict_eval = lambda x, rng: (torch.full((1, 12, 7), float("nan")), {})
        with self.assertRaises(ValueError):
            draw(obs, prompt, 14)

    def test_quantiles_preserve_gripper_and_range(self):
        low = torch.arange(7).float() - 7
        span = torch.arange(7).float() + 1
        x = torch.zeros(1, 12, 32)
        x[:, 0], x[:, 1], x[:, 2] = -1, 1, 2
        actions = policy._decode(x, low, span)
        self.assertEqual(tuple(actions.shape), (1, 12, 7))
        self.assertTrue(torch.equal(actions[0, 0], low))
        self.assertTrue(torch.equal(actions[0, 1], low + span))
        self.assertTrue(torch.equal(actions[0, 2], low + 1.5 * span))

    def test_absolute_overlay_and_strict_validation(self):
        net = torch.nn.Linear(2, 1, dtype=torch.bfloat16)
        net.bias.requires_grad_(False)
        base = net.bias.clone()
        policy._apply_overlay(net, {"weight": torch.tensor([[1., -3.]])})
        self.assertEqual(net.weight.tolist(), [[1., -3.]])
        self.assertTrue(torch.equal(net.bias, base))
        for bad in ({}, {"bias": base}, {"weight": torch.ones(2)},
                    {"weight": torch.zeros(1, 2).half()},
                    {"weight": torch.full((1, 2), float("inf"))}):
            with self.assertRaises(ValueError):
                policy._apply_overlay(net, bad)

    @unittest.skipUnless(find_spec("rlinf"), "Install the optional RLinf source to check layout")
    def test_model_layout(self):
        with torch.device("meta"):
            net = policy.build_model()
        params = [p for p in net.parameters() if p.requires_grad]
        self.assertFalse(net.training)
        self.assertEqual((net.action_chunk, net.action_horizon, net.global_step), (12, 12, 2028))
        self.assertEqual((len(params), sum(p.numel() for p in params)), (198, 432853025))
