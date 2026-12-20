import gymnasium as gym


gym.register(
    id="HCIS-CupStacking-SingleArm-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.cup_stacking_env_cfg:CupStackingEnvCfg",
    },
)


# g3 data-collection variant: wider cup positions and lighting (see cup_stacking_g3_env_cfg.py).
# generate.py uses the tuned state machine (cup_stacking_tuned.py) for this task.
gym.register(
    id="HCIS-CupStacking-SingleArm-g3-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.cup_stacking_g3_env_cfg:CupStackingG3EnvCfg",
    },
)
