"""Evaluate the released Long policy on LIBERO-Plus, one trial per variant."""
import argparse
from collections import Counter
from contextlib import redirect_stdout
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import random

import numpy as np

from . import ACTIONS, SUITE

COUNT = 2519
CATALOG_SHA = "faa87cce3e3ba434da01df7c77523a391b5f2912e4774330b0aa1be5f6a999e6"
CAMERAS = ("agentview_image", "robot0_eye_in_hand_image")
CATEGORIES = {"Background Textures", "Camera Viewpoints", "Robot Initial States",
              "Language Instructions", "Objects Layout", "Light Conditions", "Sensor Noise"}
SETTLE, HORIZON = 15, 480


def catalog(path, suite):
    data = Path(path).read_bytes()
    if sha256(data).hexdigest() != CATALOG_SHA:
        raise ValueError("Use the pinned LIBERO-Plus task_classification.json")
    rows = json.loads(data)[SUITE]
    if (len(rows) != COUNT or suite.get_num_tasks() != COUNT
            or [r["id"] for r in rows] != list(range(1, COUNT + 1))
            or [r["name"] for r in rows] != list(suite.get_task_names())
            or {r["category"] for r in rows} != CATEGORIES):
        raise ValueError("Long variant order or category mismatch")
    return rows


def selection(indices):
    if indices is None:
        return list(range(COUNT))
    if not indices or len(set(indices)) != len(indices) or any(not 0 <= i < COUNT for i in indices):
        raise ValueError("Expected distinct zero-based Long variant indices")
    return list(indices)


def check_views(obs):
    frames = [np.asarray(obs[k]) for k in CAMERAS]
    for x in frames:
        if x.shape != (256, 256, 3) or x.dtype != np.uint8 or x.max() == x.min():
            raise ValueError("Invalid or blank LIBERO-Plus camera image")
    if np.array_equal(*frames):
        raise ValueError("Both cameras have the same pixels")


def smoke_action(obs, instruction, seed):
    # Exercise a complete chunk without a model. Never compute a policy score.
    commands = np.zeros((ACTIONS, 7), dtype=np.float32)
    commands[:, -1] = -1
    commands[:6, 0], commands[6:, 0] = 0.05, -0.05
    return commands


def rollout(env, state, instruction, seed, predict, horizon):
    if not instruction.strip() or not np.isfinite(state).all():
        raise ValueError("Missing instruction or invalid initial state")
    env.seed(seed)
    env.reset()
    env.set_init_state(state)
    for _ in range(SETTLE):
        obs, _, _, _ = env.step(np.array([0., 0., 0., 0., 0., 0., -1.]))
    check_views(obs)
    start = float(env.sim.data.time)
    initial = [sha256(np.ascontiguousarray(obs[k])).hexdigest() for k in CAMERAS]
    steps = 0
    while steps < horizon:
        commands = np.asarray(predict(obs, instruction, seed))
        if (commands.shape != (ACTIONS, 7) or not np.issubdtype(commands.dtype, np.floating)
                or not np.isfinite(commands).all()):
            raise ValueError("Expected a finite 12 by 7 action chunk")
        for action in commands:
            obs, reward, done, _ = env.step(action.copy())
            steps += 1
            if not np.isfinite(reward) or not np.isfinite(env.sim.data.qpos).all():
                raise ValueError("Non-finite simulation step")
            # In Plus, done is _check_success(). Inspect each primitive action.
            if done or steps == horizon:
                break
        check_views(obs)
        if done:
            break
    elapsed = float(env.sim.data.time) - start
    if not np.isfinite(elapsed) or elapsed <= 0:
        raise ValueError("Simulation did not advance")
    return dict(steps=steps, success=bool(done), elapsed_sim=elapsed, initial_cameras=initial)


def run_case(suite, row, index, bddl_dir, env_factory, predict, *, seed, prompt, horizon, device):
    task = suite.get_task(index)
    if (task.name != row["name"] or task.problem_folder != SUITE or
            task.bddl_file != task.name + ".bddl" or Path(task.bddl_file).name != task.bddl_file):
        raise ValueError("Unexpected Long variant")
    random.seed(seed)
    np.random.seed(seed)
    state = np.asarray(suite.get_task_init_states(index)[0])
    # Plus parses the virtual name before locating the underlying BDDL file.
    env = env_factory(bddl_file_name=str(Path(bddl_dir) / SUITE / task.bddl_file),
                      camera_heights=256, camera_widths=256, render_gpu_device_id=device)
    try:
        instruction = env.language_instruction if prompt == "env" else task.language
        result = rollout(env, state, instruction, seed, predict, horizon)
        return dict(index=index, id=row["id"], name=task.name, category=row["category"],
                    difficulty=row["difficulty_level"], state_index=0, seed=seed,
                    instruction=instruction, **result)
    finally:
        env.close()


def summarize(rows, smoke):
    if not rows or len({r["index"] for r in rows}) != len(rows):
        raise ValueError("Empty or duplicated evaluation")
    counts = Counter(r["category"] for r in rows)
    result = dict(completed=len(rows), by_category=dict(sorted(counts.items())))
    if not smoke:
        def score(group):
            hits = sum(r["success"] for r in group)
            return dict(completed=len(group), hits=hits, success_rate=hits / len(group))
        result.update(score(rows))
        result["by_category"] = {c: score([r for r in rows if r["category"] == c])
                                 for c in sorted(counts)}
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--classification", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New run directory")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true", help="Two fixed chunks, no policy score")
    mode.add_argument("--release", type=Path, help="Hugging Face epoch-50 release directory")
    parser.add_argument("--indices", type=int, nargs="+", help="Zero-based subset in the supplied order")
    parser.add_argument("--prompt", choices=("env", "task"), default="env")
    parser.add_argument("--seed", type=int, default=12000)
    parser.add_argument("--render-device", type=int, default=int(os.getenv("MUJOCO_EGL_DEVICE_ID", "-1")))
    args = parser.parse_args(argv)
    if args.smoke and args.indices is None:
        args.indices = [145, 289, 682, 1101, 1493, 2078, 2402]
    indices = selection(args.indices)
    if not 0 <= args.seed <= 2**32 - COUNT:
        parser.error("Seed plus variant index must fit in uint32")
    if not os.getenv("LIBERO_CONFIG_PATH"):
        parser.error("Set LIBERO_CONFIG_PATH to the isolated Plus configuration directory")
    from liberoplus.liberoplus import benchmark, get_libero_path
    from liberoplus.liberoplus.envs import OffScreenRenderEnv
    with redirect_stdout(io.StringIO()):
        suite = benchmark.get_benchmark(SUITE)()
    labels = catalog(args.classification, suite)
    bddl_dir = get_libero_path("bddl_files")
    horizon = 2 * ACTIONS if args.smoke else HORIZON
    if args.smoke:
        predict, digest = smoke_action, None
    else:
        import torch
        from .policy import load_policy, POLICY_SHA256
        if not torch.cuda.is_available():
            raise RuntimeError("The released RLinf policy requires CUDA")
        if os.getenv("GPU_MEM_FRACTIONS"):
            torch.cuda.set_per_process_memory_fraction(float(json.loads(os.environ["GPU_MEM_FRACTIONS"])[0]), 0)
        predict, digest = load_policy(args.release), POLICY_SHA256
    plan = dict(suite=SUITE, mode="smoke" if args.smoke else "epoch50", policy_sha256=digest,
                classification_sha256=CATALOG_SHA, indices=indices, prompt_source=args.prompt,
                seed=args.seed, horizon=horizon, settle=SETTLE, chunk=ACTIONS,
                full_suite=not args.smoke and len(indices) == COUNT)
    args.output.mkdir(parents=True, exist_ok=False)
    print("PLUS_OUTPUT", args.output.absolute(), flush=True)
    (args.output / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    rows = []
    with (args.output / "episodes.jsonl").open("x") as stream:
        for i in indices:
            row = run_case(suite, labels[i], i, bddl_dir, OffScreenRenderEnv, predict,
                           seed=args.seed+i, prompt=args.prompt, horizon=horizon, device=args.render_device)
            if args.smoke:
                row["physical_done"] = row.pop("success")
            stream.write(json.dumps(row, allow_nan=False) + "\n")
            stream.flush()
            rows.append(row)
            print("PLUS_CASE", len(rows), len(indices), i, row["category"], row["steps"], flush=True)
    metrics = summarize(rows, args.smoke)
    result = dict(plan, **metrics)
    (args.output / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("PLUS_DONE", json.dumps(metrics), flush=True)
    if not args.smoke:
        print(f"LIBERO-Plus Long  epoch 50  {metrics['hits']}/{len(rows)}  {metrics['success_rate']:.2%}", flush=True)


if __name__ == "__main__":
    main()
