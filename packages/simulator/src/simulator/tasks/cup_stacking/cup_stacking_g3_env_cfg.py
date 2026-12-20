"""g3 data-collection variant of the cup-stacking task: wider cup positions and lighting.

Registered as HCIS-CupStacking-SingleArm-g3-v0. The original task
(HCIS-CupStacking-SingleArm-v0, cup_stacking_env_cfg.py) is left unchanged.

Differences from the original CupStackingEnvCfg (everything else -- scene, robot,
cameras, success check, task text -- is inherited as is):

  cup spawn      original: blue (8.95, 6.52) +-5 cm, pink (9.07, 6.43) +2..+5 cm
                 g3:       blue (8.90, 6.48), pink (9.10, 6.48), both +-12 cm
                 = the evaluation centres with the eval's +-10 cm range plus a 2 cm margin
  light          original: intensity 4500-5500, colour temperature 5300-5900 K
                 g3:       2000-8500, 2800-6800 K (eval: 2500-8000, 3000-6500 K)
  spawn override CUP_STACKING_SPAWN_AREAS (JSON) restricts a cup to an area, used by
                 scripts/datagen/fill_coverage_gaps.py to record only in coverage gaps

Why: the original ranges cover none of the eval's position cells far from the centre;
the r1 policy trained on them scored 0/50 on eval (see
docs/experiments/cup_stacking_experiment_log.md).
"""

import json
import os

from isaaclab.utils import configclass
from leisaac.utils.domain_randomization import domain_randomization

from simulator.tasks.cup_stacking.cup_stacking_env_cfg import CupStackingEnvCfg
from simulator.utils.domain_randomization import (
    choose_object_reference_forms,
    randomize_light_conditions,
    randomize_objects_apart,
)

# Nominal (centre) spawn positions of the cups, env-local metres = the eval centres.
CUP_SPAWN_CENTRES = {"blue_cup": (8.90, 6.48), "pink_cup": (9.10, 6.48)}

# Default spawn ranges, as offsets from CUP_SPAWN_CENTRES: +-0.12 m (eval uses +-0.10 m).
DEFAULT_CUP_POSE_RANGES = {
    "blue_cup": {"x": (-0.12, 0.12), "y": (-0.12, 0.12), "z": (0.0, 0.0)},
    "pink_cup": {"x": (-0.12, 0.12), "y": (-0.12, 0.12), "z": (0.0, 0.0)},
}

LIGHT_INTENSITY_RANGE = (2000.0, 8500.0)
LIGHT_COLOR_TEMPERATURE_RANGE = (2800.0, 6800.0)

# Environment variable that restricts where a cup spawns. JSON, env-local absolute
# areas in metres; cups not listed keep the default range, e.g.
#   CUP_STACKING_SPAWN_AREAS='{"blue_cup": {"x": [8.80, 8.85], "y": [6.53, 6.58]}}'
SPAWN_AREAS_ENV_VAR = "CUP_STACKING_SPAWN_AREAS"


def cup_pose_ranges_from_env() -> dict[str, dict[str, tuple[float, float]]]:
    """The cup pose ranges (offsets from CUP_SPAWN_CENTRES), applying SPAWN_AREAS_ENV_VAR if set."""
    ranges = {name: dict(r) for name, r in DEFAULT_CUP_POSE_RANGES.items()}
    raw = os.environ.get(SPAWN_AREAS_ENV_VAR, "").strip()
    if not raw:
        return ranges
    for name, area in json.loads(raw).items():
        if name not in CUP_SPAWN_CENTRES:
            raise ValueError(f"{SPAWN_AREAS_ENV_VAR}: unknown cup '{name}', expected one of {list(CUP_SPAWN_CENTRES)}")
        if "x" not in area or "y" not in area:
            raise ValueError(f"{SPAWN_AREAS_ENV_VAR}: '{name}' needs both 'x' and 'y' ranges, got {area}")
        cx, cy = CUP_SPAWN_CENTRES[name]
        ranges[name]["x"] = (float(area["x"][0]) - cx, float(area["x"][1]) - cx)
        ranges[name]["y"] = (float(area["y"][0]) - cy, float(area["y"][1]) - cy)
    print(f"[cup_stacking_g3] {SPAWN_AREAS_ENV_VAR} set: spawn offsets {ranges}", flush=True)
    return ranges


@configclass
class CupStackingG3EnvCfg(CupStackingEnvCfg):
    """Original cup-stacking task with the g3 cup position and lighting ranges (see module docstring)."""

    def __post_init__(self) -> None:
        super().__post_init__()
        # Pose ranges are offsets from init_state, so move the cups to the eval centres first.
        self.scene.blue_cup.init_state.pos = (*CUP_SPAWN_CENTRES["blue_cup"], 1.0)
        self.scene.pink_cup.init_state.pos = (*CUP_SPAWN_CENTRES["pink_cup"], 1.0)
        # Same three randomization events, in the same order, as the parent: domain_randomization
        # names them domain_randomize_0/1/2, so this replaces the parent's events instead of adding to them.
        domain_randomization(
            self,
            random_options=[
                randomize_objects_apart(pose_ranges=cup_pose_ranges_from_env(), min_distance=0.11),
                randomize_light_conditions(
                    "rect_light",
                    intensity_range=LIGHT_INTENSITY_RANGE,
                    color_variation=0.0,
                    textures=[],
                    color_temperature_range=LIGHT_COLOR_TEMPERATURE_RANGE,
                ),
                choose_object_reference_forms(self.reference_weights),
            ],
        )
