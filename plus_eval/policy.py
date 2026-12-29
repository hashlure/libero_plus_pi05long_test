"""Offline, single-environment inference for the released LIBERO-Long π₀.₅ policy."""
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np


# tsingzeyong/pi05_libero_long at c25c7975bbd57c9fa4cafc6ab4e7cf9bfa482196
POLICY_SHA256 = "f4f85464c184d12af70756e5cb81a335943d664cde5bd3643e217e94b9f1639f"
BASE = "pi05_oneshot_base/model.safetensors"
TOKENIZER = "pi05_oneshot_base/paligemma_tokenizer.model"
STATS = "pi05_oneshot_base/physical-intelligence/libero/norm_stats.json"
CONFIG = "pi05_epoch_0050/config.json"
POLICY = "pi05_epoch_0050/model.safetensors"
FILES = {
    BASE: (7473091464, "4616e4c1966a5fb063b442ea5d69857f45e873222d839b794634d87d252ab9e7"),
    TOKENIZER: (4264023, "8986bb4f423f07f8c7f70d0dbe3526fb2316056c17bae71b1ea975e77a168fc6"),
    STATS: (4507, "dae37d79a22108af83df9189c6710a3ec8e077d65b28e34bdf1da724e5ae30f1"),
    CONFIG: (957, "a7e8ece9e1ea807edc4bc89a31f9bf06ffaae90617b532d51cd3fe6af5a84339"),
    POLICY: (1731434740, POLICY_SHA256),
}
CAMERAS = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")
CHUNK = 12


def verify_files(release_dir):
    """Check the five local files before loading any parameters."""
    root = Path(release_dir).absolute()
    for key, (size, digest) in FILES.items():
        path = root / key
        if path.resolve() != path or not path.is_file() or path.stat().st_size != size:
            raise ValueError(f"Expected a regular release file of {size} bytes at {path}")
        with path.open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"SHA-256 mismatch for {key}")
    return root


def _decode(x, low, scale):
    # The seventh value already uses LIBERO's gripper convention.
    return (x[:, :CHUNK, :7].float() + 1) * .5 * scale + low


def build_model():
    """Construct the checkpoint architecture on the current torch device, including meta."""
    import torch

    # RLinf imports TorchDynamo, whose initialization exercises real tensor operators.
    with torch.device("cpu"):
        from rlinf.models.embodiment.openpi.modules.utils import set_torch_compile
        from rlinf.models.embodiment.openpi.pi0_config import Pi0Config
        from rlinf.models.embodiment.openpi.tasks.rl import Pi0RL, Pi0RLConfig

    class Model(Pi0RL):
        def decode_actions(self, x, state, *, env_name=None):
            return _decode(x, self.action_low, self.action_scale)

    set_torch_compile(False)
    cfg = Pi0Config(pi05=True, action_horizon=CHUNK, max_token_len=200,
                    discrete_state_input=False, dtype="bfloat16")
    rl = Pi0RLConfig(config_name="pi05_libero", add_value_head=True, value_after_vlm=True,
                     train_expert_only=True, noise_method="flow_sde", noise_level=.5,
                     noise_logvar_range=(.04, .10), joint_logprob=False)
    net = Model(cfg, num_steps=5, action_chunk=CHUNK, action_env_dim=7, rl_cfg=rl)
    # The unfrozen parameter names identify the epoch-50 overlay, including the value head.
    net.freeze_vlm()
    net.set_global_step(2028)
    return net.eval()


def _apply_overlay(net, weights):
    import torch

    params = {k: p for k, p in net.named_parameters() if p.requires_grad}
    if not params or params.keys() != weights.keys():
        raise ValueError("Epoch-50 parameter names differ from the RLinf model")
    with torch.no_grad():
        for key, param in params.items():
            value = weights[key]
            if (value.shape != param.shape or value.dtype != torch.float32
                    or not torch.isfinite(value).all().item()):
                raise ValueError(f"Invalid epoch-50 tensor {key}")
            param.copy_(value)


def _camera(frame, device):
    import torch
    from PIL import Image

    if frame.shape != (256, 256, 3) or frame.dtype != np.uint8:
        raise ValueError("Expected a 256×256 RGB uint8 observation")
    image = Image.fromarray(np.ascontiguousarray(frame[::-1, ::-1]))
    pixels = np.array(image.resize((224, 224), Image.Resampling.BILINEAR))
    return torch.from_numpy(pixels[None]).to(device).float() / 255 * 2 - 1


def _tokens(tokenizer, instruction, device):
    import torch

    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("Missing LIBERO instruction")
    text = instruction.strip().replace("_", " ").replace("\n", " ")
    ids = tokenizer.encode(text, add_bos=True) + tokenizer.encode("\n")
    if len(ids) > 200:
        raise ValueError("Instruction exceeds 200 tokens")
    return (torch.tensor([ids + [0] * (200 - len(ids))], device=device),
            (torch.arange(200, device=device) < len(ids))[None])


class LongPolicy:
    """Reuse one noise stream per episode. Call reset before repeating the same seed."""

    def __init__(self, net, tokenizer, observation_type, device):
        self.net, self.tokenizer = net, tokenizer
        self.observation_type, self.device = observation_type, device
        self.reset()

    def reset(self):
        self.episode = self.rng = self.tokens = None

    def __call__(self, obs, instruction, seed):
        import torch

        if (instruction, seed) != self.episode:
            self.tokens = _tokens(self.tokenizer, instruction, self.device)
            self.rng = torch.Generator(device=self.device).manual_seed(seed)
            self.episode = (instruction, seed)
        main = _camera(obs["agentview_image"], self.device)
        wrist = _camera(obs["robot0_eye_in_hand_image"], self.device)
        observation = self.observation_type(
            images=dict(zip(CAMERAS, (main, wrist, torch.zeros_like(main)))),
            image_masks={k: torch.tensor([i < 2], device=self.device) for i, k in enumerate(CAMERAS)},
            # This specific checkpoint was evaluated without proprioceptive inputs.
            state=torch.zeros((1, 32), dtype=torch.float32, device=self.device),
            tokenized_prompt=self.tokens[0], tokenized_prompt_mask=self.tokens[1],
        )
        with torch.no_grad():
            actions, _ = self.net._predict_eval(observation, rng=self.rng)
        if actions.shape != (1, CHUNK, 7) or not torch.isfinite(actions).all().item():
            raise ValueError("Invalid 12×7 action chunk")
        return actions[0].float().cpu().numpy()


def load_policy(release_dir):
    """Load the One-Shot base and replace its matching parameters with the epoch-50 values."""
    import sentencepiece
    import torch
    from safetensors.torch import load_file
    from rlinf.models.embodiment.openpi.checkpoint import load_base_safetensors
    from rlinf.models.embodiment.openpi.modules.model import Observation

    root = verify_files(release_dir)
    stats = json.loads((root / STATS).read_bytes())["norm_stats"]["actions"]
    low, high = (np.asarray(stats[q][:7], dtype=np.float32) for q in ("q01", "q99"))
    if low.shape != (7,) or high.shape != (7,) or not np.all(high > low):
        raise ValueError("Invalid action quantiles")
    tokenizer = sentencepiece.SentencePieceProcessor(model_file=str(root / TOKENIZER))
    net = build_model()
    load_base_safetensors(net, root / BASE)
    net.to_bfloat16_for_selected_params("bfloat16")
    _apply_overlay(net, load_file(str(root / POLICY), device="cpu"))
    net.register_buffer("action_low", torch.from_numpy(low), persistent=False)
    net.register_buffer("action_scale", torch.from_numpy(high - low + 1e-6), persistent=False)
    device = torch.device("cuda", 0)
    return LongPolicy(net.requires_grad_(False).to(device).eval(), tokenizer, Observation, device)
