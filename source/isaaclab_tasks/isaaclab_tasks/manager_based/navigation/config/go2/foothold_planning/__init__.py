"""Flat-ground asynchronous Go2 foothold tracking."""

import gymnasium as gym

for suffix, config in (("", "FootholdEnvCfg"), ("-Play", "FootholdEnvCfg_PLAY")):
    gym.register(
        id=f"Isaac-Foothold-Planning-Unitree-Go2{suffix}-v0",
        entry_point=f"{__name__}.foothold_env:FootholdEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.foothold_env_cfg:{config}",
            "rsl_rl_cfg_entry_point": f"{__name__}.agents.rsl_rl_ppo_cfg:RunnerCfg",
        },
    )
