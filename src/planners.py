"""
Планирование по "воображаемым" роллаутам в RSSM: MPC-цикл (сравниваем
кандидатные последовательности действий, выбираем лучшую, выполняем первый
шаг, повторяем на следующем реальном шаге).

Реализованы:
  - RandomShootingPlanner -- сэмплируем N случайных последовательностей
    действий длины H, оцениваем каждую, берём лучшую.
  - CEMPlanner -- Cross-Entropy Method: несколько итераций
    сэмплирование -> отбор элиты -> обновление распределения действий.

Objective (что оптимизируем) -- варианты:
  - "reward"   : сумма предсказанных world-model'ью наград по горизонту
                 (baseline "world model без VLM").
  - "vlm"      : максимум VLM-скора по декодированным кадрам ВСЕХ шагов
                 роллаута (не только последнего!) -- как и требуется в
                 задании, скоринг применяется к будущим кадрам целиком.
  - "reward+vlm": сумма обеих компонент (не используется в основном
                 сравнении baseline'ов, оставлено как доп. опция).
"""
import numpy as np
import torch

from world_model import action_to_onehot
from env_wrapper import N_ACTIONS


@torch.no_grad()
def _imagine_batch(model, h0, z0, action_seqs, horizon):
    """
    action_seqs: LongTensor (N, horizon) -- кандидатные последовательности действий.
    h0, z0: (1, h_dim), (1, z_dim) -- текущее posterior-состояние (без батча).
    Возвращает список decoded-кадров (torch, (N,horizon,3,H,W)) и rewards (N,horizon).
    """
    N = action_seqs.shape[0]
    h = h0.repeat(N, 1)
    z = z0.repeat(N, 1)
    frames_over_time = []
    rewards_over_time = []
    for t in range(horizon):
        a_oh = action_to_onehot(action_seqs[:, t], batch_size=N)
        h, z = model.imagine_step(h, z, a_oh)
        frames_over_time.append(model.decode(h, z))          # (N,3,H,W)
        rewards_over_time.append(model.predict_reward(h, z))  # (N,)
    frames = torch.stack(frames_over_time, dim=1)   # (N, horizon, 3, H, W)
    rewards = torch.stack(rewards_over_time, dim=1)  # (N, horizon)
    return frames, rewards


def _vlm_objective(frames, vlm_scorer, text_goal):
    """frames: torch (N, horizon, 3, H, W) in [0,1]. Возвращает (N,) -- max по горизонту."""
    N, Hh, C, Hh_, Ww = frames.shape
    imgs = frames.permute(0, 1, 3, 4, 2).cpu().numpy()  # (N, horizon, H, W, 3)
    imgs_flat = imgs.reshape(N * Hh, Hh_, Ww, C)
    scores_flat = vlm_scorer.score(imgs_flat, text_goal)  # (N*horizon,)
    scores = scores_flat.reshape(N, Hh)
    return scores.max(axis=1)  # лучшее приближение к цели за весь роллаут


class RandomShootingPlanner:
    def __init__(self, model, horizon=12, n_candidates=256, objective="vlm",
                 vlm_scorer=None, text_goal=None):
        self.model = model
        self.horizon = horizon
        self.n_candidates = n_candidates
        self.objective = objective
        self.vlm_scorer = vlm_scorer
        self.text_goal = text_goal

    def plan(self, h0, z0, rng):
        seqs = torch.tensor(
            rng.randint(0, N_ACTIONS, size=(self.n_candidates, self.horizon)),
            dtype=torch.long,
        )
        frames, rewards = _imagine_batch(self.model, h0, z0, seqs, self.horizon)
        scores = self._score(frames, rewards)
        best = int(np.argmax(scores))
        return int(seqs[best, 0].item()), scores[best]

    def _score(self, frames, rewards):
        if self.objective == "reward":
            return rewards.sum(dim=1).cpu().numpy()
        elif self.objective == "vlm":
            return _vlm_objective(frames, self.vlm_scorer, self.text_goal)
        elif self.objective == "reward+vlm":
            r = rewards.sum(dim=1).cpu().numpy()
            v = _vlm_objective(frames, self.vlm_scorer, self.text_goal)
            return r + v
        elif self.objective == "random":
            return np.random.rand(frames.shape[0])
        else:
            raise ValueError(self.objective)


class CEMPlanner:
    """Cross-Entropy Method поверх той же imagination-модели."""

    def __init__(self, model, horizon=12, n_candidates=256, n_elite=32,
                 n_iters=3, objective="vlm", vlm_scorer=None, text_goal=None):
        self.model = model
        self.horizon = horizon
        self.n_candidates = n_candidates
        self.n_elite = n_elite
        self.n_iters = n_iters
        self.objective = objective
        self.vlm_scorer = vlm_scorer
        self.text_goal = text_goal

    def plan(self, h0, z0, rng):
        # распределение -- категориальное по каждому шагу горизонта, старт -- равномерное
        probs = np.full((self.horizon, N_ACTIONS), 1.0 / N_ACTIONS)
        best_first_action = 0
        best_score = -1e18
        for it in range(self.n_iters):
            seqs_np = np.stack([
                rng.choice(N_ACTIONS, size=self.n_candidates, p=probs[t])
                for t in range(self.horizon)
            ], axis=1)  # (N, horizon)
            seqs = torch.tensor(seqs_np, dtype=torch.long)
            frames, rewards = _imagine_batch(self.model, h0, z0, seqs, self.horizon)
            scores = self._score(frames, rewards)

            elite_idx = np.argsort(-scores)[:self.n_elite]
            if scores[elite_idx[0]] > best_score:
                best_score = scores[elite_idx[0]]
                best_first_action = int(seqs_np[elite_idx[0], 0])

            elite_seqs = seqs_np[elite_idx]  # (n_elite, horizon)
            for t in range(self.horizon):
                counts = np.bincount(elite_seqs[:, t], minlength=N_ACTIONS).astype(np.float64)
                probs[t] = (counts + 1e-3) / (counts.sum() + N_ACTIONS * 1e-3)

        return best_first_action, best_score

    def _score(self, frames, rewards):
        if self.objective == "reward":
            return rewards.sum(dim=1).cpu().numpy()
        elif self.objective == "vlm":
            return _vlm_objective(frames, self.vlm_scorer, self.text_goal)
        elif self.objective == "reward+vlm":
            r = rewards.sum(dim=1).cpu().numpy()
            v = _vlm_objective(frames, self.vlm_scorer, self.text_goal)
            return r + v
        else:
            raise ValueError(self.objective)
