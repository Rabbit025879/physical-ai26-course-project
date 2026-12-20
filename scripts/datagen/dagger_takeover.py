"""Record recovery demos: the trained policy drives until it goes wrong, then the state machine takes over.

STATUS (2026-12-20): NOT TESTED and not used for any dataset or result in this repository.
It has never been run end to end; check it on a few episodes before relying on it.

Why: the ACT policy's remaining eval failures are mostly "never lifted": the hand comes down
off-centre and pushes the blue cup away (docs/experiments/cup_stacking_experiment_log.md).
The state-machine demos never show such states, so the policy never saw how to recover from
them. This script puts the robot in exactly those states (by letting the policy drive) and
records how the expert gets out of them.

Method: expert takeover / intervention data, the DAgger family (Ross et al. 2011,
"A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning",
arXiv:1011.0686; HG-DAgger, Kelly et al. 2019, arXiv:1810.02890, where an expert takes over
when the learner errs). Here the "expert" is the tuned state machine (cup_stacking_tuned.py),
which is closed-loop in position, so it can start from whatever pose the policy left behind.

Per env and per episode:
  1. The policy (e.g. ACT r1-improve3, horizon 50) drives from the reset. Nothing is recorded.
  2. Takeover as soon as one trigger fires:
       pushed   with the gripper open, the blue cup moved more than --push_m in xy from its start
       missed   the policy has commanded the gripper closed for --missed_close_steps steps
                but the blue cup is still on the table (< 1 cm)
       stalled  --max_policy_steps steps passed and the blue cup is not lifted
       random   (only with --random_takeover_prob > 0) a random step in --random_takeover_window,
                to also cover states where nothing has gone wrong yet
     If the policy lifts the blue cup (--lift_m) before any trigger, the env is dropped: the
     policy handled this scene, so there is nothing to recover from.
  3. A fresh state machine for that env starts at phase 0 from the current pose: move above
     the blue cup (wherever it is now), descend, grasp, place, as in a normal demo. Only these
     frames are recorded (env.record_env_mask, read by simulator.utils.lerobot_recorder).
  4. The episode is saved if the state machine's graded success check passes at its end.
     Each saved episode therefore starts in a state the policy produced and shows a full
     expert recovery; its first frame is not the usual home pose.

Each env gets its own state machine instance, because takeovers happen at different steps.
A round ends when every env is either finished or dropped; finished envs hold still.

Notes for using the data:
  - The episode metadata's cup start positions are those at the reset, before the policy
    may have pushed the cup; the per-frame observations show the real positions.
  - Keep the takeover reason per episode: outputs/dagger/<name>/takeovers.jsonl.
  - Do not record on the eval scenes. This uses the training task (g3), whose scenes are drawn
    from --seed, not the eval task's fixed scenes.

Usage (sim environment, repository root; source scripts/sim_env.sh first):
  .venv-sim/bin/python scripts/datagen/dagger_takeover.py \\
      --task HCIS-CupStacking-SingleArm-g3-v0 --num_envs 5 --num_episodes 200 \\
      --policy_checkpoint_path outputs/train/act_r1-improve3_b32/checkpoints/last/pretrained_model \\
      --policy_action_horizon 50 \\
      --record --lerobot_dataset_repo_id physical-ai-g3/cup-stacking-r1-improve3-dagger \\
      --device cuda --enable_cameras --headless
  Optional: CUP_STACKING_SPAWN_AREAS='{"blue_cup": {"x": [8.78, 8.87], "y": [6.36, 6.60]}}' to spend
  the episodes where the policy fails most (the far rows).
"""

import multiprocessing

if multiprocessing.get_start_method() != "spawn":
    multiprocessing.set_start_method("spawn", force=True)

import argparse
import copy
import json
import os
import signal
import time

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Policy-then-expert takeover recording (DAgger-style recovery demos).")
parser.add_argument("--task", type=str, default="HCIS-CupStacking-SingleArm-g3-v0", help="Training task id (not the eval task).")
parser.add_argument("--num_envs", type=int, default=5)
parser.add_argument("--num_episodes", type=int, required=True, help="Episodes to run (policy attempts, saved or not).")
parser.add_argument("--seed", type=int, default=None, help="Env seed; default time-based (printed).")
parser.add_argument("--policy_type", type=str, default="lerobot-act")
parser.add_argument("--policy_checkpoint_path", type=str, required=True)
parser.add_argument("--policy_action_horizon", type=int, default=None, help="n_action_steps override, e.g. 50.")
parser.add_argument("--policy_language_instruction", type=str, default=None)
# Takeover triggers.
parser.add_argument("--push_m", type=float, default=0.02,
                    help="'pushed': blue cup xy displacement (m) while the gripper is open (closing fingers centre the cup by ~1 cm).")
parser.add_argument("--lift_m", type=float, default=0.03, help="Blue cup rise (m) that counts as the policy lifting it.")
parser.add_argument("--missed_close_steps", type=int, default=80,
                    help="'missed': steps of closed gripper with the cup still on the table (< 1 cm). A good grasp lifts within ~40.")
parser.add_argument("--max_policy_steps", type=int, default=600, help="'stalled': policy steps without lift.")
parser.add_argument("--random_takeover_prob", type=float, default=0.0, help="Share of envs given a 'random' takeover step.")
parser.add_argument("--random_takeover_window", type=str, default="150,400", help="'random' takeover step range a,b.")
# Recording.
parser.add_argument("--record", action="store_true", help="Save the takeover episodes (otherwise a dry run).")
parser.add_argument("--lerobot_dataset_repo_id", type=str, default=None)
parser.add_argument("--lerobot_dataset_fps", type=int, default=60)
parser.add_argument("--log_dir", type=str, default=None, help="Default outputs/dagger/<dataset name or 'dry_run'>.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(vars(args_cli))
simulation_app = app_launcher.app

import gymnasium as gym
import simulator.tasks  # noqa: F401
import torch
from isaaclab.managers import DatasetExportMode, TerminationTermCfg
from isaaclab_tasks.utils import parse_env_cfg

from simulator.datagen.state_machine.cup_stacking_tuned import CupStackingTunedStateMachine
from simulator.utils.lerobot_sync_policy import (
    LeRobotSyncPolicy,
    get_camera_infos,
    get_policy_type,
    preprocess_obs_dict,
)

_GRIPPER_DIM = 7  # action = 7 arm joint targets + 1 gripper command (< 0 = close)

# Per-env phase of an episode.
POLICY, EXPERT, FINISHED, DROPPED = 0, 1, 2, 3


def set_success_term(env, mask: torch.Tensor) -> None:
    """Tell the recorder which envs succeeded; it reads the 'success' term at the next reset (as generate.py)."""
    mask = mask.to(device=env.device, dtype=torch.bool).clone()
    if "success" not in env.termination_manager.active_terms:
        return
    env.termination_manager.set_term_cfg("success", TerminationTermCfg(func=lambda env: mask))
    env.termination_manager.compute()


def configure_env_cfg(env_cfg) -> None:
    """No time-out or task success termination: this script decides when an episode ends."""
    if hasattr(env_cfg.terminations, "time_out"):
        env_cfg.terminations.time_out = None
    if args_cli.record:
        env_cfg.recorders.dataset_export_mode = DatasetExportMode.EXPORT_SUCCEEDED_ONLY
        env_cfg.recorders.dataset_export_dir_path = "./datasets"
        env_cfg.recorders.dataset_filename = "dagger"
        env_cfg.terminations.success = TerminationTermCfg(
            func=lambda env: torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        )
    else:
        if hasattr(env_cfg.terminations, "success"):
            env_cfg.terminations.success = None
        env_cfg.recorders = None


def main():
    if args_cli.record and not args_cli.lerobot_dataset_repo_id:
        raise ValueError("--record needs --lerobot_dataset_repo_id")
    rand_lo, rand_hi = (int(v) for v in args_cli.random_takeover_window.split(","))

    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs)
    env_cfg.use_teleop_device("keyboard")  # same action space as generate.py, i.e. as the training data
    env_cfg.seed = args_cli.seed if args_cli.seed is not None else int(time.time())
    print(f"[dagger] env seed = {env_cfg.seed}", flush=True)
    configure_env_cfg(env_cfg)
    env = gym.make(args_cli.task, cfg=env_cfg).unwrapped

    if args_cli.record:
        from leisaac.enhance.datasets.lerobot_dataset_handler import LeRobotDatasetCfg
        from simulator.utils.lerobot_recorder import LeRobotRecorderManager

        del env.recorder_manager
        env.recorder_manager = LeRobotRecorderManager(
            env_cfg.recorders,
            LeRobotDatasetCfg(repo_id=args_cli.lerobot_dataset_repo_id, fps=args_cli.lerobot_dataset_fps),
            env,
        )

    log_dir = args_cli.log_dir or os.path.join(
        "outputs/dagger", args_cli.lerobot_dataset_repo_id.split("/")[-1] if args_cli.record else "dry_run"
    )
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, "takeovers.jsonl")
    log = open(log_path, "a")
    log.write(json.dumps({"type": "run", "args": vars(args_cli), "env_seed": env_cfg.seed}) + "\n")

    num_envs, device = env.num_envs, env.device

    # One state machine per env (takeovers happen at different steps). setup() moves the robot to
    # its rest pose to calibrate, so run it once and copy the calibrated machine.
    base_sm = CupStackingTunedStateMachine()
    base_sm.setup(env)
    sms = [copy.deepcopy(base_sm) for _ in range(num_envs)]

    with torch.inference_mode():
        obs_dict, _ = env.reset()

    def instructions():
        if args_cli.policy_language_instruction is not None:
            return args_cli.policy_language_instruction
        if hasattr(env_cfg, "task_text"):
            return [env_cfg.task_text(env, e) for e in range(num_envs)]
        return getattr(env_cfg, "task_description", None)

    policy_obs = preprocess_obs_dict(obs_dict["policy"], instructions())
    policy = LeRobotSyncPolicy(
        policy_type=get_policy_type(args_cli.policy_type),
        pretrained_name_or_path=args_cli.policy_checkpoint_path,
        camera_infos=get_camera_infos(env, policy_obs),
        actions_per_chunk=args_cli.policy_action_horizon,
        device=args_cli.device,
    )

    interrupted = False

    def on_sigint(signum, frame):
        nonlocal interrupted
        interrupted = True
        print("\n[dagger] Ctrl+C: finishing the current round's bookkeeping and exiting.")

    signal.signal(signal.SIGINT, on_sigint)

    blue, pink = env.scene["blue_cup"], env.scene["pink_cup"]
    episodes_done, saved_total = 0, 0
    counts = {"pushed": 0, "missed": 0, "stalled": 0, "random": 0, "policy_lifted": 0, "fell": 0}
    first_round = True
    try:
        while simulation_app.is_running() and not interrupted and episodes_done < args_cli.num_episodes:
            batch = min(num_envs, args_cli.num_episodes - episodes_done)
            with torch.inference_mode():
                if not first_round:
                    obs_dict, _ = env.reset()  # the recorder exports the previous round here
                first_round = False
                set_success_term(env, torch.zeros(num_envs, dtype=torch.bool))
                language = instructions()
                policy.reset()
                for sm in sms:
                    sm.reset()

                mode = torch.full((num_envs,), POLICY, dtype=torch.long)
                mode[batch:] = DROPPED  # extra envs of a final partial round do nothing useful
                env.record_env_mask = torch.zeros(num_envs, dtype=torch.bool)
                blue_start = blue.data.root_pos_w.clone()
                closed_steps = torch.zeros(num_envs, dtype=torch.long)
                random_step = torch.full((num_envs,), -1, dtype=torch.long)
                for e in range(batch):
                    if torch.rand(1).item() < args_cli.random_takeover_prob:
                        random_step[e] = int(torch.randint(rand_lo, rand_hi + 1, (1,)).item())
                takeover_info: dict[int, dict] = {}
                success = torch.zeros(num_envs, dtype=torch.bool)
                last_action = None
                step = 0

                while simulation_app.is_running() and not interrupted:
                    active = [e for e in range(num_envs) if mode[e] in (POLICY, EXPERT)]
                    if not active:
                        break
                    policy_obs = preprocess_obs_dict(obs_dict["policy"], language)
                    action = policy.get_action(policy_obs).to(device).float()
                    if last_action is None:
                        last_action = action.clone()

                    blue_pos = blue.data.root_pos_w
                    lift = (blue_pos[:, 2] - blue_start[:, 2]).cpu()
                    push = torch.linalg.norm(blue_pos[:, :2] - blue_start[:, :2], dim=-1).cpu()
                    fell = (blue_pos[:, 2] < 0.0).cpu() | (pink.data.root_pos_w[:, 2] < 0.0).cpu()

                    for e in range(num_envs):
                        if mode[e] == POLICY:
                            closed_steps[e] = closed_steps[e] + 1 if action[e, _GRIPPER_DIM] < 0 else 0
                            reason = None
                            if fell[e]:
                                mode[e] = DROPPED
                                counts["fell"] += 1
                                continue
                            if lift[e] >= args_cli.lift_m:
                                mode[e] = DROPPED
                                counts["policy_lifted"] += 1
                                continue
                            if closed_steps[e] == 0 and push[e] > args_cli.push_m:
                                reason = "pushed"
                            elif closed_steps[e] >= args_cli.missed_close_steps and lift[e] < 0.01:
                                reason = "missed"
                            elif step >= args_cli.max_policy_steps:
                                reason = "stalled"
                            elif random_step[e] >= 0 and step >= random_step[e]:
                                reason = "random"
                            if reason is not None:
                                mode[e] = EXPERT
                                sms[e].reset()
                                env.record_env_mask[e] = True
                                counts[reason] += 1
                                takeover_info[e] = {
                                    "reason": reason,
                                    "step": step,
                                    "blue_push_m": round(float(push[e]), 4),
                                    "gripper_closed_steps": int(closed_steps[e]),
                                }
                        elif mode[e] == EXPERT and fell[e]:
                            mode[e] = DROPPED
                            env.record_env_mask[e] = False
                            counts["fell"] += 1

                    # Compose this step's action: policy, expert (row e of its own machine), or hold.
                    for e in range(num_envs):
                        if mode[e] == EXPERT:
                            action[e] = sms[e].get_action(env)[e]
                        elif mode[e] in (FINISHED, DROPPED):
                            action[e] = last_action[e]
                    obs_dict, _, _, _, _ = env.step(action)
                    last_action = action.clone()
                    step += 1

                    for e in range(num_envs):
                        if mode[e] == EXPERT:
                            sms[e].advance()
                            if sms[e].is_episode_done:
                                success[e] = bool(sms[e].success_mask(env)[e])
                                mode[e] = FINISHED
                                env.record_env_mask[e] = False

                set_success_term(env, success)
                for e in range(batch):
                    record = {"type": "episode", "episode": episodes_done + e, "env": e, "takeover": e in takeover_info,
                              "saved": bool(success[e])}
                    record.update(takeover_info.get(e, {}))
                    log.write(json.dumps(record) + "\n")
                log.flush()
                saved_total += int(success[:batch].sum())
                episodes_done += batch
                print(
                    f"[dagger] episodes {episodes_done}/{args_cli.num_episodes}: saved {saved_total}; "
                    f"takeovers {counts}",
                    flush=True,
                )
        with torch.inference_mode():
            env.reset()  # export the last round
    finally:
        log.write(json.dumps({"type": "summary", "episodes": episodes_done, "saved": saved_total, "counts": counts}) + "\n")
        log.close()
        if args_cli.record and hasattr(env.recorder_manager, "finalize"):
            env.recorder_manager.finalize()
        print(f"[dagger] done: {episodes_done} episodes, {saved_total} saved; log {log_path}", flush=True)
        env.close()
        simulation_app.close()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback

        traceback.print_exc()
        os._exit(1)
