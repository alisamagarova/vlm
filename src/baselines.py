"""Три сравниваемых метода (baseline'ы) с единым интерфейсом act(...)."""
import numpy as np
import torch

from env_wrapper import N_ACTIONS
from world_model import action_to_onehot
from planners import CEMPlanner


class RandomAgent:
    name = "random"

    def __init__(self, seed=0):
        self.rng = np.random.RandomState(seed)

    def reset(self):
        pass

    def act(self, frame, model=None):
        return self.rng.randint(N_ACTIONS)


class WorldModelAgent:
    """Планирование в learned world model. objective="reward" или "vlm"."""

    def __init__(self, model, objective, seed=0, horizon=10, n_candidates=48,
                 n_elite=8, n_iters=2, vlm_scorer=None, text_goal=None):
        self.model = model
        self.objective = objective
        self.rng = np.random.RandomState(seed)
        self.planner = CEMPlanner(
            model, horizon=horizon, n_candidates=n_candidates, n_elite=n_elite,
            n_iters=n_iters, objective=objective, vlm_scorer=vlm_scorer, text_goal=text_goal,
        )
        self.name = "world_model" if objective == "reward" else f"world_model_{objective}"
        self.h, self.z = None, None

    def reset(self):
        self.h, self.z = self.model.init_state(1)

    @torch.no_grad()
    def act(self, frame, model=None):
        # Обновляем posterior-состояние по РЕАЛЬНОМУ кадру (фильтрация).
        # На самом первом шаге эпизода ещё нет предыдущего действия -- используем
        # h=0 (из init_state) и произвольный action-плейсхолдер; это вносит
        # небольшую неточность только в самую первую оценку состояния эпизода.
        embed = self.model.encoder(
            torch.tensor(frame.transpose(2, 0, 1)[None], dtype=torch.float32)
        )
        if not hasattr(self, "_last_action"):
            self._last_action = 0
        a_oh = action_to_onehot(self._last_action)
        self.h, self.z, _, _ = self.model.observe_step(self.h, self.z, a_oh, embed)

        action, score = self.planner.plan(self.h, self.z, self.rng)
        self._last_action = action
        return action
