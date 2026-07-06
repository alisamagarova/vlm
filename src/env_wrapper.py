"""
Обёртка над MiniGrid: возвращает маленькие RGB-кадры (для world model и VLM),
плюс служебную "истинную" информацию (позиция агента/цели) -- используется
ТОЛЬКО для подсчёта success rate при оценке, не передаётся агенту/планировщику.

Среда: MiniGrid-Empty-6x6-v0 -- одна комната, агент должен дойти до зелёной
цели в углу. Цель фиксирована окружением; текстовая формулировка задачи,
которую видит VLM-скорер: "agent at the green goal".
"""
import numpy as np
import gymnasium as gym
import minigrid  # noqa: F401  -- регистрирует окружения MiniGrid
from minigrid.wrappers import RGBImgObsWrapper

ENV_ID = "MiniGrid-Empty-6x6-v0"
TILE_SIZE = 8          # размер тайла в пикселях -> кадр 48x48x3
FRAME_HW = 6 * TILE_SIZE
ACTIONS = ["left", "right", "forward"]  # используем только 3 полезных действия
N_ACTIONS = len(ACTIONS)
# Индексы действий MiniGrid: 0=turn left, 1=turn right, 2=move forward
ACTION_IDS = [0, 1, 2]


def make_raw_env(seed=None):
    env = gym.make(ENV_ID, tile_size=TILE_SIZE, render_mode="rgb_array")
    env = RGBImgObsWrapper(env, tile_size=TILE_SIZE)
    return env


class GridWorldEnv:
    """Тонкая обёртка с удобным API: reset()->frame, step(a)->frame,r,done,info."""

    def __init__(self, seed=None, max_steps=40):
        self.env = make_raw_env()
        self.max_steps = max_steps
        self._t = 0
        self._seed = seed

    def reset(self, seed=None):
        s = seed if seed is not None else self._seed
        obs, info = self.env.reset(seed=s)
        self._t = 0
        frame = obs["image"].astype(np.float32) / 255.0  # HWC in [0,1]
        return frame, self._true_info()

    def step(self, action_idx):
        a = ACTION_IDS[action_idx]
        obs, reward, terminated, truncated, info = self.env.step(a)
        self._t += 1
        done = terminated or truncated or (self._t >= self.max_steps)
        frame = obs["image"].astype(np.float32) / 255.0
        ti = self._true_info()
        ti["success"] = bool(terminated and reward > 0)
        return frame, float(reward), done, ti

    def _true_info(self):
        u = self.env.unwrapped
        goal_pos = None
        for i in range(u.grid.width):
            for j in range(u.grid.height):
                c = u.grid.get(i, j)
                if c is not None and c.type == "goal":
                    goal_pos = (i, j)
                    break
            if goal_pos is not None:
                break
        return {
            "agent_pos": tuple(u.agent_pos),
            "agent_dir": int(u.agent_dir),
            "goal_pos": goal_pos,
        }

    def render_rgb(self):
        return self.env.render()

    def close(self):
        self.env.close()


def frame_to_chw(frame_hwc: np.ndarray) -> np.ndarray:
    return np.transpose(frame_hwc, (2, 0, 1))


def frame_to_hwc(frame_chw: np.ndarray) -> np.ndarray:
    return np.transpose(frame_chw, (1, 2, 0))
