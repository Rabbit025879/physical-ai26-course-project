# g3 COPY of scripts/rollout.py that also saves camera frames of every evaluated
# episode, to see HOW the policy fails in eval. The course's rollout.py is left
# untouched; this file is identical to it except for:
#   - the --save_frames_dir / --save_frames_every arguments
#   - the RolloutFrameSaver class
#   - a few lines in main() that feed frames to the saver and write
#     <save_frames_dir>/ep<NNNN>_<succeeded|failed>.png after each round
# Results (success count, outputs/rollout/*.jsonl) are the same as rollout.py.
# Usage (sim environment, repository root):
#   .venv-sim/bin/python scripts/rollout_save_frames.py --task=eval/cup_stacking_eval.py \
#       --policy_type=lerobot-act --policy_checkpoint_path=<ckpt> --eval_rounds=50 --num_envs=5 \
#       --headless --enable_cameras --save_frames_dir outputs/rollout_frames/<run_name>
# If rollout.py changes upstream, re-copy it and re-apply the pieces above.
#
# --- original header of rollout.py ---
# Synchronous LeRobot rollout script for LeIsaac.
# Derived partially from upstream LeIsaac
# `scripts/evaluation/policy_inference.py`
# (https://github.com/LightwheelAI/leisaac/blob/main/scripts/evaluation/policy_inference.py
# @ SHA 6b933e80786a69eb27d47503d11725c9c846566e), trimmed to local LeRobot
# inference and extended with a dual-viewport setup, a debug shape printer,
# and an in-process LeRobotSyncPolicy.

"""Run local LeRobot policy inference in the same process as Isaac Sim."""

"""Launch Isaac Sim Simulator first."""
import json as _json
import multiprocessing
from pathlib import Path as _Path


# Fields that newer LeRobot adds at training time but the inference-side
# LeRobot installed in the worker image doesn't accept. They're all
# training-only (LoRA, torch.compile, image-preproc) and safe to strip
# from the checkpoint's config.json before from_pretrained() reads it.
# Extend whenever draccus.utils.DecodingError surfaces a new field.
_LEROBOT_INCOMPAT_CONFIG_FIELDS: tuple[str, ...] = (
    "use_peft",
    "resize_shape",
    "crop_ratio",
    "compile_model",
    "compile_mode",
)


def _patch_lerobot_config(checkpoint_dir: str) -> None:
    """Strip known-incompatible fields from <checkpoint>/config.json.

    Idempotent — running twice is fine. Errors are swallowed; if config.json
    is missing or unreadable the original from_pretrained call will still
    surface a helpful message.
    """
    cfg_path = _Path(checkpoint_dir) / "config.json"
    if not cfg_path.is_file():
        return
    try:
        with cfg_path.open("r") as f:
            cfg = _json.load(f)
    except (OSError, ValueError) as exc:
        print(f"[rollout] config.json read skipped: {exc}", flush=True)
        return
    stripped = [k for k in _LEROBOT_INCOMPAT_CONFIG_FIELDS if k in cfg]
    if not stripped:
        return
    for k in stripped:
        cfg.pop(k, None)
    try:
        with cfg_path.open("w") as f:
            _json.dump(cfg, f, indent=2)
        print(
            f"[rollout] stripped LeRobot-incompatible config fields: {stripped}",
            flush=True,
        )
    except OSError as exc:
        print(f"[rollout] config.json patch skipped: {exc}", flush=True)




if multiprocessing.get_start_method() != "spawn":
    multiprocessing.set_start_method("spawn", force=True)

import argparse

from isaaclab.app import AppLauncher

POLICY_TYPES = [
    "lerobot-diffusion",
    "lerobot-act",
    "lerobot-smolvla",
    "lerobot-pi0",
    "lerobot-pi05",
    "lerobot-vqbet",
    "lerobot-tdmpc",
    "lerobot-sac",
    "lerobot-groot",
    "lerobot-xvla",
]

parser = argparse.ArgumentParser(
    description="Evaluate a local LeRobot checkpoint in the Isaac Lab simulation."
)
parser.add_argument(
    "--task",
    type=str,
    default=None,
    help="Task Gym id, evaluation .py file, or module:Class reference.",
)
parser.add_argument(
    "--step_hz", type=int, default=60, help="Environment stepping rate in Hz."
)
parser.add_argument(
    "--seed",
    type=int,
    default=42,
    help="Seed of the global object-position, lighting, and instruction/reference sequence; keep fixed to replicate results.",
)
parser.add_argument(
    "--episode_length_s",
    type=float,
    default=None,
    help="Episode timeout in seconds. Defaults to the task's episode_length_s (the graded value for eval files).",
)
parser.add_argument(
    "--eval_rounds",
    type=int,
    default=0,
    help=(
        "Number of evaluation rounds. 0 means don't add time out termination, policy will run until success or manual"
        " reset."
    ),
)
parser.add_argument(
    "--policy_type",
    type=str,
    required=True,
    choices=POLICY_TYPES,
    help="Local LeRobot policy type: lerobot-<type>, where <type> is the --policy.type used in training.",
)
parser.add_argument(
    "--policy_action_horizon",
    type=int,
    default=None,
    help=(
        "Number of actions executed per policy inference. Overrides n_action_steps of the checkpoint;"
        " defaults to the checkpoint value."
    ),
)
parser.add_argument(
    "--policy_language_instruction",
    type=str,
    default=None,
    help="Language instruction of the policy.",
)
parser.add_argument(
    "--policy_checkpoint_path",
    type=str,
    required=True,
    help="Path to the local LeRobot checkpoint.",
)
parser.add_argument(
    "--debug_policy_shapes",
    action="store_true",
    help="Print observation and action tensor shapes around each local LeRobot inference call.",
)
parser.add_argument(
    "--num_envs",
    type=int,
    default=1,
    help=(
        "Number of environments to simulate in parallel. Each round evaluates this many"
        " episodes concurrently; the policy is batched across envs and reset between rounds."
    ),
)
parser.add_argument(
    "--save_frames_dir",
    type=str,
    default=None,
    help=(
        "Optional (g3 addition, off by default): save one PNG per evaluated episode to this folder,"
        " named ep<NNNN>_<status>.png, with camera frames sampled every --save_frames_every steps"
        " plus the last frame before the episode ended. For looking at how the policy fails."
    ),
)
parser.add_argument(
    "--perturb_std",
    type=float,
    default=0.0,
    help=(
        "Optional (g3 addition, off by default): perturbation test. Add temporally correlated noise"
        " (AR(1), the same process as DART recording) with this std in rad to the 7 arm joint targets the"
        " policy outputs, during the first --perturb_steps steps of every episode; the gripper is never"
        " perturbed. The noise depends only on --perturb_seed and the episode index, so two policies"
        " evaluated with the same settings get identical noise. 0 = off (normal rollout)."
    ),
)
parser.add_argument("--perturb_steps", type=int, default=240, help="Steps perturbed per episode (240 = 4 s at 60 Hz).")
parser.add_argument("--perturb_smoothing", type=float, default=0.9, help="AR(1) coefficient of the perturbation noise.")
parser.add_argument("--perturb_seed", type=int, default=None, help="Seed of the perturbation noise; defaults to --seed.")
parser.add_argument(
    "--save_frames_every",
    type=int,
    default=120,
    help="Steps between saved frames when --save_frames_dir is set (120 steps = 2 s at 60 Hz).",
)


AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(vars(args_cli))
simulation_app = app_launcher.app

import inspect
import math
import os
import time
import traceback
from typing import Any

import omni.ui as ui
import omni.kit.app
import omni.kit.viewport.utility as vp_util

import carb
import gymnasium as gym
import numpy as np
import omni
import torch
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.sensors import Camera
from isaaclab_tasks.utils import parse_env_cfg
from lerobot.async_inference.helpers import raw_observation_to_observation
from lerobot.policies.factory import get_policy_class, make_pre_post_processors
from lerobot.policies.utils import populate_queues
from lerobot.utils.constants import ACTION, OBS_IMAGES


import leisaac  # noqa: F401
import simulator.tasks  # noqa: F401
from simulator.tasks.external import resolve_task
from simulator import FRANKA_JOINT_NAMES
from simulator.utils.rollout_log import RolloutLogWriter, asset_pose, file_sha256, start_factors


def setup_dual_viewports():
    """Setup dual viewports: wrist camera view and front camera view."""
    perspective_path = "/World/envs/env_0/Robot/panda_hand/wrist"

    # Get main viewport window
    v1_window = ui.Workspace.get_window("Viewport")
    if not v1_window:
        print("Error: Main viewport window not found")
        return

    v1_api = vp_util.get_viewport_from_window_name("Viewport")
    if v1_api:
        v1_api.camera_path = perspective_path

    # Get or create secondary viewport window
    v2_window = ui.Workspace.get_window("Viewport 2")
    if not v2_window:
        v2_window = vp_util.create_viewport_window("Viewport 2")
        # Important: Wait for UI to register the new window
        omni.kit.app.get_app().update()  # Synchronous frame update

    v2_api = vp_util.get_viewport_from_window_name("Viewport 2")
    if v2_api:
        v2_api.camera_path = "/World/envs/env_0/front_camera"

    # Ensure both windows exist before docking
    if v1_window and v2_window:
        # Wait for UI to stabilize before docking
        omni.kit.app.get_app().update()

        # Attempt docking with error handling
        try:
            v2_window.dock_in(v1_window, ui.DockPosition.RIGHT)
            print("Viewports docked: [Viewport (Persp)] | [Viewport 2 (Camera)]")
        except Exception as e:
            print(f"Docking failed: {str(e)}")
            # Alternative docking approach if direct docking fails
            try:
                # Try docking after another frame
                omni.kit.app.get_app().update()
                v2_window.dock_in(v1_window, ui.DockPosition.RIGHT)
                print("Viewports docked on second attempt")
            except Exception as e2:
                print(f"Second docking attempt failed: {str(e2)}")
    else:
        print("Error: Could not find one or both viewport windows for docking.")


class RateLimiter:
    """Convenience class for enforcing rates in loops."""

    def __init__(self, hz):
        self.hz = hz
        self.last_time = time.time()
        self.sleep_duration = 1.0 / hz
        self.render_period = min(0.0166, self.sleep_duration)

    def sleep(self, env):
        next_wakeup_time = self.last_time + self.sleep_duration
        while time.time() < next_wakeup_time:
            time.sleep(self.render_period)
            env.sim.render()

        self.last_time = self.last_time + self.sleep_duration
        if self.last_time < time.time():
            while self.last_time < time.time():
                self.last_time += self.sleep_duration


class Controller:
    def __init__(self):
        self._appwindow = omni.appwindow.get_default_app_window()
        self._input = carb.input.acquire_input_interface()
        self._keyboard = self._appwindow.get_keyboard()
        self._keyboard_sub = self._input.subscribe_to_keyboard_events(
            self._keyboard,
            self._on_keyboard_event,
        )
        self.reset_state = False

    def __del__(self):
        if (
            hasattr(self, "_input")
            and hasattr(self, "_keyboard")
            and hasattr(self, "_keyboard_sub")
        ):
            self._input.unsubscribe_from_keyboard_events(
                self._keyboard, self._keyboard_sub
            )
            self._keyboard_sub = None

    def reset(self):
        self.reset_state = False

    def _on_keyboard_event(self, event, *args, **kwargs):
        if event.type == carb.input.KeyboardEventType.KEY_PRESS:
            if event.input.name == "R":
                self.reset_state = True
        return True


def _shape_summary(value: Any) -> str:
    if isinstance(value, torch.Tensor):
        return f"Tensor(shape={tuple(value.shape)}, dtype={value.dtype}, device={value.device})"
    if isinstance(value, np.ndarray):
        return f"ndarray(shape={value.shape}, dtype={value.dtype})"
    return type(value).__name__


def _print_mapping_shapes(title: str, values: dict[str, Any]) -> None:
    print(title)
    for key in sorted(values):
        print(f"  {key}: {_shape_summary(values[key])}")


class LeRobotSyncPolicy:
    """Local LeRobot inference path matching the async server pipeline."""

    def __init__(
        self,
        policy_type: str,
        pretrained_name_or_path: str,
        camera_infos: dict[str, tuple[int, int]],
        actions_per_chunk: int | None,
        device: str,
        debug_policy_shapes: bool = False,
    ):
        self.device = device
        self.debug_policy_shapes = debug_policy_shapes
        self.state_joint_names = FRANKA_JOINT_NAMES
        self.action_dim = 8

        self.lerobot_features = self._build_lerobot_features(camera_infos)
        self.camera_keys = list(camera_infos.keys())

        print(
            f"Loading local LeRobot policy '{policy_type}' from {pretrained_name_or_path}...",
            flush=True,
        )
        # Strip training-only fields that newer LeRobot adds but the
        # inference-side LeRobot doesn't accept. Safe because these flags
        # never affect inference. See _patch_lerobot_config above.
        _patch_lerobot_config(pretrained_name_or_path)
        policy_class = get_policy_class(policy_type)
        self.policy = policy_class.from_pretrained(pretrained_name_or_path, local_files_only=True)
        self.policy.to(device)
        self.policy.eval()
        if actions_per_chunk is not None:
            self._override_n_action_steps(actions_per_chunk)
        print(f"[SyncPolicy] {self._config_horizon_summary()}", flush=True)

        device_override = {"device": device}
        self.preprocessor, self.postprocessor = make_pre_post_processors(
            self.policy.config,
            pretrained_path=pretrained_name_or_path,
            preprocessor_overrides={
                "device_processor": device_override,
                "rename_observations_processor": {"rename_map": {}},
            },
            postprocessor_overrides={"device_processor": device_override},
        )
        print("Local LeRobot policy is ready.", flush=True)

    def _override_n_action_steps(self, n_action_steps: int) -> None:
        """Replace n_action_steps of the loaded checkpoint, within the limits the policy supports."""
        config = self.policy.config
        if not hasattr(config, "n_action_steps"):
            raise ValueError(
                f"--policy_action_horizon is not supported by '{config.type}': its config has no n_action_steps."
            )
        if n_action_steps <= 0:
            raise ValueError(f"--policy_action_horizon must be positive, got {n_action_steps}.")
        if getattr(config, "temporal_ensemble_coeff", None) is not None and n_action_steps != 1:
            raise ValueError("--policy_action_horizon must be 1 for ACT with temporal ensembling.")
        if hasattr(config, "horizon") and hasattr(config, "n_obs_steps"):
            # Diffusion Policy keeps actions[n_obs_steps - 1 : n_obs_steps - 1 + n_action_steps] of the horizon.
            max_steps = config.horizon - config.n_obs_steps + 1
        else:
            max_steps = getattr(config, "chunk_size", None)
        if max_steps is not None and n_action_steps > max_steps:
            raise ValueError(
                f"--policy_action_horizon={n_action_steps} exceeds the {max_steps} actions that one inference of"
                f" this checkpoint predicts."
            )
        print(
            f"[SyncPolicy] n_action_steps: checkpoint {config.n_action_steps} -> override {n_action_steps}",
            flush=True,
        )
        config.n_action_steps = n_action_steps
        # The action queues are sized from n_action_steps, so rebuild them.
        self.reset()

    def reset(self):
        policy_reset = getattr(self.policy, "reset", None)
        if callable(policy_reset):
            policy_reset()

    def _build_lerobot_features(
        self, camera_infos: dict[str, tuple[int, int]]
    ) -> dict[str, dict]:
        features = {
            "observation.state": {
                "dtype": "float32",
                "shape": (len(self.state_joint_names),),
                "names": [f"{joint_name}.pos" for joint_name in self.state_joint_names],
            }
        }
        for camera_key, camera_image_shape in camera_infos.items():
            features[f"observation.images.{camera_key}"] = {
                "dtype": "image",
                "shape": (camera_image_shape[0], camera_image_shape[1], 3),
                "names": ["height", "width", "channels"],
            }
        return features

    def _build_raw_observation(
        self, observation_dict: dict, env_index: int
    ) -> dict[str, Any]:
        raw_observation = {
            key: observation_dict[key].cpu().numpy().astype(np.uint8)[env_index]
            for key in self.camera_keys
        }
        task = observation_dict["task_description"]
        # One text for every env, or one per env (the colors named in the text differ between envs).
        raw_observation["task"] = task[env_index] if isinstance(task, list) else task

        joint_pos = observation_dict["joint_pos"].cpu().numpy()

        for joint_index, joint_name in enumerate(self.state_joint_names):
            raw_observation[f"{joint_name}.pos"] = joint_pos[env_index, joint_index].item()

        return raw_observation

    def _collate_observations(self, obs_list: list[dict[str, Any]]) -> dict[str, Any]:
        """Stack per-env prepared observations into a single batched observation.

        Each entry in ``obs_list`` carries a leading batch dim of 1 (one env),
        so tensors concatenate along dim 0 into a (num_envs, ...) batch that the
        policy's ``select_action`` consumes in one call. GROOT's per-env
        language encoding can produce different token lengths, so tensor
        dimensions after the batch dimension are padded before concatenation.
        """
        if len(obs_list) == 1:
            return obs_list[0]
        collated: dict[str, Any] = {}
        for key in obs_list[0]:
            values = [obs[key] for obs in obs_list]
            first = values[0]
            if isinstance(first, torch.Tensor):
                if any(value.shape[1:] != first.shape[1:] for value in values[1:]):
                    max_shape = tuple(max(value.shape[dim] for value in values) for dim in range(1, first.ndim))
                    pad_value = self._tensor_batch_pad_value(key)
                    padded = []
                    for value in values:
                        target = value.new_full((value.shape[0], *max_shape), pad_value)
                        # Eagle's tokenizer is configured for left padding;
                        # preserve that convention for token ids and masks.
                        left_pad = "input_ids" in key or "attention_mask" in key
                        starts = [0] * (value.ndim - 1)
                        if left_pad:
                            starts[-1] = max_shape[-1] - value.shape[-1]
                        slices = (slice(None),) + tuple(
                            slice(start, start + size) for start, size in zip(starts, value.shape[1:])
                        )
                        target[slices] = value
                        padded.append(target)
                    values = padded
                collated[key] = torch.cat(values, dim=0)
            elif isinstance(first, list):
                collated[key] = [item for value in values for item in value]
            else:
                collated[key] = values
        return collated

    def _tensor_batch_pad_value(self, key: str) -> float | int:
        """Return the correct padding value for a variable-length processor tensor."""
        if "mask" in key:
            return 0
        if "input_ids" in key:
            # GROOT's processor owns the tokenizer used for Eagle inputs. Read
            # its pad id instead of assuming that the tokenizer uses zero.
            for step in getattr(self.preprocessor, "steps", []):
                processor = getattr(step, "_proc", None)
                tokenizer = getattr(processor, "tokenizer", None)
                pad_id = getattr(tokenizer, "pad_token_id", None)
                if pad_id is not None:
                    return pad_id
            return 0
        return 0

    def _config_horizon_summary(self) -> str:
        names = ["chunk_size", "n_action_steps", "action_chunk_size", "action_horizon"]
        values = []
        for name in names:
            if hasattr(self.policy.config, name):
                values.append(f"{name}={getattr(self.policy.config, name)}")
        return ", ".join(values) if values else "no known horizon fields found"

    def _prepare_observation(self, raw_observation: dict[str, Any]) -> dict[str, Any]:
        observation = raw_observation_to_observation(
            raw_observation,
            self.lerobot_features,
            self.policy.config.image_features,
        )
        if self.debug_policy_shapes:
            _print_mapping_shapes("[SyncPolicy] Prepared observation:", observation)

        observation = self.preprocessor(observation)
        if self.debug_policy_shapes:
            _print_mapping_shapes("[SyncPolicy] Preprocessed observation:", observation)
        return observation

    def _predict_lerobot_actions(self, observation: dict[str, Any]) -> torch.Tensor:
        with torch.inference_mode():
            action = self.policy.select_action(observation)
        return self.postprocessor(action)

    def _convert_actions_to_leisaac(self, action_tensor: torch.Tensor) -> np.ndarray:
        actions = action_tensor.to("cpu").numpy()
        if actions.shape[-1] != self.action_dim:
            raise ValueError(f"Expected {self.action_dim} action values, got {actions.shape[-1]}.")
        return actions

    def get_action(self, observation_dict: dict) -> torch.Tensor:
        num_envs = observation_dict["joint_pos"].shape[0]
        obs_batch = []
        for env_index in range(num_envs):
            raw_observation = self._build_raw_observation(observation_dict, env_index)
            if self.debug_policy_shapes and env_index == 0:
                _print_mapping_shapes("[SyncPolicy] Raw observation (env 0):", raw_observation)
            obs_batch.append(self._prepare_observation(raw_observation))

        observation = self._collate_observations(obs_batch)
        action_tensor = self._predict_lerobot_actions(observation)
        actions = self._convert_actions_to_leisaac(action_tensor)
        # actions: (num_envs, action_dim) — one action per env for this step.
        return torch.from_numpy(actions)


def preprocess_obs_dict(obs_dict: dict, language_instruction: str):
    obs_dict["task_description"] = language_instruction
    return obs_dict


def get_policy_type(policy_type_arg: str) -> str:
    if not policy_type_arg.startswith("lerobot-"):
        raise ValueError(
            f"rollout.py only supports local LeRobot policies, got '{policy_type_arg}'. "
            "Use --policy_type=lerobot-<type>."
        )
    return policy_type_arg.split("lerobot-", 1)[1]


def get_camera_infos(
    env: ManagerBasedRLEnv, policy_obs_dict: dict
) -> dict[str, tuple[int, int]]:
    camera_infos = {}
    for key, sensor in env.scene.sensors.items():
        if isinstance(sensor, Camera) and key in policy_obs_dict:
            camera_infos[key] = sensor.image_shape
    return camera_infos


def _repo_relative(path: str) -> str:
    relative = os.path.relpath(path)
    return path if relative.startswith("..") else relative


def open_rollout_log(env_cfg, task_id: str, env) -> RolloutLogWriter:
    """Start the per-episode log outputs/rollout/<timestamp>.jsonl, read by `store.py compare --rollout-log`.

    Call after the first reset: the header records the robot base and fixed object poses, which never change.
    It also records the eval file path and its SHA-256, so a log can be traced back to the exact eval settings.
    """
    eval_file = _repo_relative(inspect.getsourcefile(type(env_cfg)))
    eval_sha = file_sha256(eval_file)
    path = os.path.join("outputs", "rollout", f"{time.strftime('%Y%m%d-%H%M%S')}.jsonl")
    header = {
        "eval_file": eval_file,
        "eval_sha256": eval_sha,
        "task": task_id,
        "seed": args_cli.seed,
        "checkpoint": args_cli.policy_checkpoint_path,
        "num_envs": args_cli.num_envs,
        "episode_length_s": env_cfg.episode_length_s,
        "robot_base": asset_pose(env.scene, "robot"),
        "fixed_objects": {name: asset_pose(env.scene, name) for name in getattr(env_cfg, "fixed_object_names", [])},
    }
    if args_cli.perturb_std > 0:  # g3: only present in perturbation-test logs
        header["perturbation"] = {
            "std_rad": args_cli.perturb_std, "steps": args_cli.perturb_steps,
            "smoothing": args_cli.perturb_smoothing, "seed": perturbation_seed(),
            "dims": "arm joints 1-7",
        }
    writer = RolloutLogWriter(path, header)
    print(f"[rollout] per-episode log: {writer.path}", flush=True)

    return writer


def perturbation_seed() -> int:
    return args_cli.seed if args_cli.perturb_seed is None else args_cli.perturb_seed


def perturbation_noise(first_episode: int, num_envs: int, device) -> torch.Tensor:
    """AR(1) noise (steps, num_envs, 7) for one round (g3 perturbation test).

    n_t = s * n_{t-1} + sqrt(1 - s^2) * std * xi_t, n_{-1} = 0. Env e of the round gets the noise of
    episode first_episode + e, drawn from its own generator, so the noise of an episode depends only
    on the perturbation seed and the episode index, not on the policy or on the round layout.
    """
    s, std, steps = args_cli.perturb_smoothing, args_cli.perturb_std, args_cli.perturb_steps
    out = torch.zeros(steps, num_envs, 7)
    for e in range(num_envs):
        gen = torch.Generator().manual_seed(perturbation_seed() * 1_000_003 + first_episode + e)
        xi = torch.randn(steps, 7, generator=gen)
        n = torch.zeros(7)
        for t in range(steps):
            n = s * n + math.sqrt(1.0 - s * s) * std * xi[t]
            out[t, e] = n
    return out.to(device)


class RolloutFrameSaver:
    """Collects camera frames of each env during a round and writes one PNG per episode (g3 addition).

    Frames are taken from the observation the policy sees *before* each step, so the
    last frame of an episode is the scene just before it ended (after the step that
    ends it, Isaac Lab has already auto-reset that env). Only used with --save_frames_dir.
    """

    THUMB_W = 256

    def __init__(self, out_dir: str, every: int, camera_keys: list[str]):
        os.makedirs(out_dir, exist_ok=True)
        self.out_dir, self.every, self.camera_keys = out_dir, max(1, every), camera_keys
        self.frames: dict[int, list[tuple[int, list[np.ndarray]]]] = {}
        self.last: dict[int, tuple[int, list[np.ndarray]]] = {}

    @staticmethod
    def _to_uint8(image: torch.Tensor) -> np.ndarray:
        array = image.detach().float().cpu().numpy()
        if array.max() <= 1.0:
            array = array * 255.0
        return np.clip(array, 0, 255).astype(np.uint8)[..., :3]

    def _grab(self, obs: dict, env_id: int) -> list[np.ndarray]:
        return [self._to_uint8(obs[key][env_id]) for key in self.camera_keys]

    def start_round(self, num_envs: int) -> None:
        self.frames = {e: [] for e in range(num_envs)}
        self.last = {}

    def observe(self, obs: dict, step: int, active: torch.Tensor) -> None:
        """Keep every `every`-th frame of each still-running env."""
        if step % self.every:
            return
        for env_id in torch.nonzero(active).flatten().tolist():
            self.frames[env_id].append((step, self._grab(obs, env_id)))

    def episode_ended(self, obs_before_step: dict, step: int, env_ids: list[int]) -> None:
        for env_id in env_ids:
            self.last[env_id] = (step, self._grab(obs_before_step, env_id))

    def write(self, env_id: int, episode: int, status: str) -> str:
        from PIL import Image, ImageDraw

        samples = list(self.frames.get(env_id, []))
        if env_id in self.last:
            samples.append(self.last[env_id])
        if not samples:
            return ""
        first = samples[0][1][0]
        thumb_h = self.THUMB_W * first.shape[0] // first.shape[1]
        label_h = 16
        rows = len(self.camera_keys)
        sheet = Image.new("RGB", (self.THUMB_W * len(samples), 24 + rows * (thumb_h + label_h)), "white")
        draw = ImageDraw.Draw(sheet)
        draw.text((6, 6), f"rollout episode {episode}  {status}", fill="black")
        for col, (step, images) in enumerate(samples):
            for row, (key, image) in enumerate(zip(self.camera_keys, images)):
                x, y = col * self.THUMB_W, 24 + row * (thumb_h + label_h)
                draw.text((x + 4, y + 2), f"{key} t={step / args_cli.step_hz:.1f}s", fill="black")
                sheet.paste(Image.fromarray(image).resize((self.THUMB_W, thumb_h)), (x, y + label_h))
        path = os.path.join(self.out_dir, f"ep{episode:04d}_{status}.png")
        sheet.save(path)
        return path


class EpisodeOutcomeTracker:
    """Tracks the cups of every env during a round, to classify HOW each episode ended (g3 addition).

    Per episode it keeps the start positions, the highest blue-cup z, the largest pink-cup
    displacement, and the positions just before the episode ended (read before the step
    that ends it, since Isaac Lab auto-resets the env inside that step). write() appends
    one JSON line per episode to <save_frames_dir>/outcomes.jsonl, with an outcome label:

      succeeded         success term fired
      never_lifted      blue cup never rose 2 cm above its start (grasp failed)
      held_at_timeout   blue cup still in the air when time ran out
      off_centre_on_pink  blue cup resting on the pink cup but outside the 2 cm xy tolerance
      dropped           blue cup was lifted but ended on the table
    plus knocked_pink = true when the pink cup moved more than 2 cm.
    """

    LIFT_M, PINK_MOVED_M = 0.02, 0.02
    # Cups are spawned slightly above the table and settle in the first frames, so the
    # reference ("start") positions are taken after this many steps.
    SETTLE_STEPS = 30

    def __init__(self, path: str, blue: str = "blue_cup", pink: str = "pink_cup"):
        self.path, self.blue, self.pink = path, blue, pink

    def _positions(self, env) -> tuple[torch.Tensor, torch.Tensor]:
        return env.scene[self.blue].data.root_pos_w.clone(), env.scene[self.pink].data.root_pos_w.clone()

    def start_round(self, env) -> None:
        self.blue_start, self.pink_start = self._positions(env)
        self.blue_max_z = self.blue_start[:, 2].clone()
        self.pink_max_move = torch.zeros(env.num_envs, device=self.blue_start.device)
        self.blue_last, self.pink_last = self.blue_start.clone(), self.pink_start.clone()
        self.steps = 0

    def before_step(self, env, active: torch.Tensor) -> None:
        """Record the state of the still-running envs; the values of finished envs stay frozen."""
        blue, pink = self._positions(env)
        self.steps += 1
        if self.steps == self.SETTLE_STEPS:  # settled reference positions (see SETTLE_STEPS)
            self.blue_start[active], self.pink_start[active] = blue[active], pink[active]
            self.blue_max_z[active] = blue[active, 2]
            self.pink_max_move[active] = 0.0
        self.blue_last[active], self.pink_last[active] = blue[active], pink[active]
        self.blue_max_z[active] = torch.maximum(self.blue_max_z[active], blue[active, 2])
        move = torch.linalg.norm(pink[:, :2] - self.pink_start[:, :2], dim=1)
        self.pink_max_move[active] = torch.maximum(self.pink_max_move[active], move[active])

    def write(self, env_id: int, episode: int, status: str) -> None:
        b0, b, p = self.blue_start[env_id], self.blue_last[env_id], self.pink_last[env_id]
        lifted = float(self.blue_max_z[env_id] - b0[2]) > self.LIFT_M
        off = (b - p).tolist()
        if status == "succeeded":
            outcome = "succeeded"
        elif not lifted:
            outcome = "never_lifted"
        elif float(b[2] - b0[2]) > 0.03 and float(b[2] - p[2]) > 0.11:
            outcome = "held_at_timeout"
        elif 0.05 < off[2] < 0.12:
            outcome = "off_centre_on_pink"
        else:
            outcome = "dropped"
        record = {
            "episode": episode, "status": status, "outcome": outcome,
            "knocked_pink": float(self.pink_max_move[env_id]) > self.PINK_MOVED_M,
            "blue_max_lift": round(float(self.blue_max_z[env_id] - b0[2]), 4),
            "pink_max_move": round(float(self.pink_max_move[env_id]), 4),
            "final_blue_minus_pink": [round(v, 4) for v in off],
        }
        with open(self.path, "a") as f:
            f.write(_json.dumps(record) + "\n")


def reset_rollout_round(env, episode_start: int):
    """Reset a round with factors keyed by counted episode id.

    IsaacLab may auto-reset an env that finishes early.  The reset events use
    this context to restore that env's current factors during an auto-reset,
    so policy completion time cannot consume later counted episodes.  The
    episode ids are global, so ``num_envs`` only interleaves one fixed episode
    sequence across environment slots.
    """
    env._rollout_episode_ids = [episode_start + env_id for env_id in range(env.num_envs)]
    env._rollout_explicit_reset = True
    try:
        return env.reset()
    finally:
        env._rollout_explicit_reset = False


def main():
    task_id = resolve_task(args_cli.task)
    args_cli.task = task_id
    env_cfg = parse_env_cfg(task_id, device=args_cli.device, num_envs=args_cli.num_envs)
    robot_name = getattr(env_cfg, "robot_name", None)
    if robot_name != "franka_panda":
        raise ValueError(f"rollout.py supports Franka Panda tasks only, got robot_name={robot_name!r}.")
    # Same action space and robot settings as data collection.
    env_cfg.use_joint_position_actions()
    env_cfg.seed = args_cli.seed
    print(f"[rollout] seed = {env_cfg.seed}", flush=True)
    if args_cli.episode_length_s is not None:
        env_cfg.episode_length_s = args_cli.episode_length_s
    print(f"[rollout] episode_length_s = {env_cfg.episode_length_s}", flush=True)

    if args_cli.eval_rounds <= 0:
        if hasattr(env_cfg.terminations, "time_out"):
            env_cfg.terminations.time_out = None
    max_episode_count = args_cli.eval_rounds
    env_cfg.recorders = None

    env: ManagerBasedRLEnv = gym.make(task_id, cfg=env_cfg).unwrapped

    # Warm up the renderer before the first reset. Headless Isaac Sim with
    # camera observations otherwise hangs the first env.reset() while the
    # Vulkan / DLSS / shader pipeline compiles — the worker sees no output
    # for several minutes and the eval looks dead. A handful of app updates
    # forces shader compilation and material warm-up to happen here, where
    # we can attribute it.
    print("[rollout] warming up renderer (20 app updates)...", flush=True)
    for _ in range(20):
        simulation_app.update()
    print("[rollout] resetting environment...", flush=True)
    # Every env interaction -- reset included -- must run under inference_mode.
    # IsaacLab's asset data buffers (e.g. RigidObjectData.root_link_pose_w) are
    # lazily refilled from PhysX on first access after a sim step, so whichever
    # mode the *step* runs in decides whether those cached tensors are inference
    # tensors. A reset outside inference_mode then does an in-place write
    # (`self._data.root_link_pose_w[env_ids] = ...`) on an inference tensor and
    # raises "Inplace update to inference tensor outside InferenceMode".
    with torch.inference_mode():
        obs_dict, _ = reset_rollout_round(env, 0)
        rollout_log = open_rollout_log(env_cfg, task_id, env)
    print("[rollout] env.reset() returned", flush=True)

    def instructions():
        """The task text per env after a reset: --policy_language_instruction for all, or each env's own text."""
        if args_cli.policy_language_instruction is not None:
            return args_cli.policy_language_instruction
        if hasattr(env_cfg, "task_text"):
            return [env_cfg.task_text(env, e) for e in range(env.num_envs)]
        return getattr(env_cfg, "task_description", None)

    language_instruction = instructions()
    policy_obs_dict = preprocess_obs_dict(obs_dict["policy"], language_instruction)
    camera_infos = get_camera_infos(env, policy_obs_dict)
    print(
        f"[rollout] camera_infos = {camera_infos}; loading policy...",
        flush=True,
    )

    policy = LeRobotSyncPolicy(
        policy_type=get_policy_type(args_cli.policy_type),
        pretrained_name_or_path=args_cli.policy_checkpoint_path,
        camera_infos=camera_infos,
        actions_per_chunk=args_cli.policy_action_horizon,
        device=args_cli.device,
        debug_policy_shapes=args_cli.debug_policy_shapes,
    )

    rate_limiter = RateLimiter(args_cli.step_hz)
    controller = Controller()
    controller.reset()

    setup_dual_viewports()

    outcome_tracker = (
        EpisodeOutcomeTracker(os.path.join(args_cli.save_frames_dir, "outcomes.jsonl")) if args_cli.save_frames_dir else None
    )
    frame_saver = (
        RolloutFrameSaver(args_cli.save_frames_dir, args_cli.save_frames_every, list(camera_infos))
        if args_cli.save_frames_dir
        else None
    )

    # Parallel evaluation runs `num_envs` episodes per synchronized round. All
    # envs reset together, step in lockstep on a batched policy call, and the
    # policy is reset at each round boundary so its internal queues never mix
    # state across episodes. IsaacLab may auto-reset an env once it terminates;
    # reset events restore its current round factors, and we latch each env's
    # FIRST outcome (success vs. time out) via `done_mask`.
    num_envs = env.num_envs
    success_count, episodes_done = 0, 0
    # The first round starts from the reset above, which already produced obs_dict.
    needs_reset = False
    while simulation_app.is_running():
        if max_episode_count > 0 and episodes_done >= max_episode_count:
            break
        # Last round may need fewer than num_envs episodes; only count those.
        batch = (
            num_envs
            if max_episode_count <= 0
            else min(num_envs, max_episode_count - episodes_done)
        )
        print(
            f"[Evaluation] Evaluating episodes {episodes_done + 1}-{episodes_done + batch} "
            f"across {num_envs} parallel env(s)..."
        )

        if needs_reset:
            with torch.inference_mode():
                obs_dict, _ = reset_rollout_round(env, episodes_done)
        needs_reset = True
        # Initial positions, lighting, and instructions of this round's episodes, right after reset.
        with torch.inference_mode():
            round_factors = start_factors(env.scene, env_cfg, range(batch))
        language_instruction = instructions()
        for offset, factors in enumerate(round_factors):
            episode_index = episodes_done + offset
            instruction = (
                language_instruction[offset]
                if isinstance(language_instruction, (list, tuple))
                else language_instruction
            )
        policy.reset()
        controller.reset()
        done_mask = torch.zeros(num_envs, dtype=torch.bool, device=env.device)
        success_mask = torch.zeros(num_envs, dtype=torch.bool, device=env.device)
        # A final partial round still has a full simulator batch, but only the
        # first ``batch`` envs are counted.  Mark the remainder inactive so a
        # slow/failed extra env cannot keep the round alive or affect results.
        done_mask[batch:] = True
        if frame_saver is not None:
            frame_saver.start_round(num_envs)
        if outcome_tracker is not None:
            with torch.inference_mode():
                outcome_tracker.start_round(env)
        step = 0
        noise = (perturbation_noise(episodes_done, num_envs, env.device)
                 if args_cli.perturb_std > 0 else None)

        while simulation_app.is_running():
            with torch.inference_mode():
                if controller.reset_state:
                    controller.reset()
                    break

                policy_obs_dict = preprocess_obs_dict(
                    obs_dict["policy"], language_instruction
                )
                actions = policy.get_action(policy_obs_dict).to(env.device)
                if noise is not None and step < noise.shape[0]:
                    actions = actions.clone()
                    actions[:, :7] += noise[step]
                if outcome_tracker is not None:
                    outcome_tracker.before_step(env, ~done_mask)
                if frame_saver is not None:
                    frame_saver.observe(policy_obs_dict, step, ~done_mask)
                    obs_before_step = {k: policy_obs_dict[k].clone() for k in frame_saver.camera_keys}
                obs_dict, _, reset_terminated, reset_time_outs, _ = env.step(actions)
                step += 1

                newly_done = (reset_terminated | reset_time_outs) & ~done_mask
                if frame_saver is not None and bool(newly_done.any()):
                    frame_saver.episode_ended(obs_before_step, step, torch.nonzero(newly_done).flatten().tolist())
                # A success DoneTerm reports via `terminated`; time out via `truncated`.
                success_mask |= reset_terminated & newly_done
                done_mask |= reset_terminated | reset_time_outs
                if bool(done_mask.all()):
                    break
                if rate_limiter:
                    rate_limiter.sleep(env)

        for e in range(batch):
            status = "succeeded" if success_mask[e] else "failed" if done_mask[e] else "aborted"
            instruction = language_instruction[e] if isinstance(language_instruction, list) else language_instruction
            rollout_log.write_episode(episodes_done + e, status, round_factors[e], instruction)
            if frame_saver is not None:
                frame_saver.write(e, episodes_done + e, status)
            if outcome_tracker is not None:
                outcome_tracker.write(e, episodes_done + e, status)
        rollout_log.flush()

        round_success = int(success_mask[:batch].sum().item())
        success_count += round_success
        episodes_done += batch
        print(
            f"[Evaluation] round done: {round_success}/{batch} succeeded; "
            f"cumulative success rate: {success_count / episodes_done:.3f} "
            f"[{success_count}/{episodes_done}]"
        )

    if max_episode_count > 0:
        print(
            f"[Evaluation] Final success rate: {success_count / max_episode_count:.3f} "
            f" [{success_count}/{max_episode_count}]"
        )

    rollout_log.close()
    print(
        f"[rollout] per-episode log written to {rollout_log.path}; compare it with your dataset's store:"
        f" uv run python scripts/store.py compare --store stores/<repo_name> --spec <your spec>.ttl --rollout-log {rollout_log.path}",
        flush=True,
    )

    env.close()
    simulation_app.close()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        # Isaac Sim can hang on shutdown after an error; exit hard so the shell sees the failure.
        os._exit(1)
