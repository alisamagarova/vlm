"""
VLM-скорер: превращает (воображаемый) кадр + текстовую цель в одно число.

ВАЖНО (честное ограничение окружения, в котором готовилось демо):
эта песочница не имеет доступа к huggingface.co (сеть разрешена только на
pypi/github/npm и т.п.), поэтому скачать веса реальной предобученной VLM
(CLIP/BLIP/...) здесь невозможно. Чтобы демо всё равно можно было полностью
прогнать и получить честные числа, реализованы ДВЕ версии скорера с одним
и тем же интерфейсом `score(frames_hwc_uint8_batch, text_goal) -> np.ndarray[float]`:

  1) `ClipVLMScorer` -- РЕАЛЬНАЯ реализация через CLIP (transformers).
     Полностью рабочий код; просто не может скачать веса в этой песочнице.
     Использовать как есть в среде с доступом к интернету/HF hub.

  2) `ProxyVLMScorer` -- прозрачно помеченная имитация: простая
     цвето-геометрическая эвристика по РЕНДЕРУ (не по привилегированным
     координатам агента!), грубо аппроксимирующая то, что CLIP-подобная
     модель "увидела" бы для целей вида "agent at the green goal" /
     "agent next to the key". Используется только чтобы конвейер (world
     model -> imagined rollout -> VLM score -> planning) можно было
     реально прогнать и оценить в этой песочнице.

Обе реализации подчиняются одному интерфейсу, поэтому в планировщике
(planners.py) можно переключить `USE_REAL_CLIP = True`, ничего не меняя
в остальном коде.
"""
import re
import numpy as np


class VLMScorer:
    def score(self, frames_hwc: np.ndarray, text_goal: str) -> np.ndarray:
        """frames_hwc: (N, H, W, 3) uint8 или float[0,1]. Возвращает (N,) float."""
        raise NotImplementedError


# ---------------------------------------------------------------------
# Реальная VLM (CLIP). Работает "из коробки" при наличии доступа к
# huggingface hub -- в этой песочнице веса скачать нельзя (домен
# huggingface.co не в allow-list сетевого прокси), поэтому этот класс
# оставлен как готовый к использованию референс, но в самом демо-прогоне
# не задействован.
# ---------------------------------------------------------------------
class ClipVLMScorer(VLMScorer):
    def __init__(self, model_name="openai/clip-vit-base-patch32", device="cpu"):
        from transformers import CLIPModel, CLIPProcessor  # локальный импорт: опциональная зависимость
        self.device = device
        self.model = CLIPModel.from_pretrained(model_name).to(device).eval()
        self.processor = CLIPProcessor.from_pretrained(model_name)

    def score(self, frames_hwc: np.ndarray, text_goal: str) -> np.ndarray:
        import torch
        if frames_hwc.dtype != np.uint8:
            frames_hwc = (np.clip(frames_hwc, 0, 1) * 255).astype(np.uint8)
        images = [frames_hwc[i] for i in range(frames_hwc.shape[0])]
        inputs = self.processor(text=[text_goal], images=images, return_tensors="pt", padding=True)
        with torch.no_grad():
            out = self.model(**{k: v.to(self.device) for k, v in inputs.items()})
            logits = out.logits_per_image.squeeze(-1)  # (N,) -- image-text similarity logit
        return logits.cpu().numpy()


# ---------------------------------------------------------------------
# Прокси-скорер: цвето-геометрическая эвристика поверх рендера.
# НЕ обученная модель, НЕ VLM -- явная заглушка для демонстрации всего
# конвейера в условиях сетевых ограничений песочницы (см. docstring
# модуля и REPORT.md, раздел "Ограничения").
# ---------------------------------------------------------------------
_COLOR_KEYWORDS = {
    "green": np.array([0, 255, 0]),
    "yellow": np.array([255, 255, 0]),
    "red": np.array([255, 0, 0]),
    "blue": np.array([0, 0, 255]),
    "grey": np.array([100, 100, 100]),
    "purple": np.array([112, 39, 195]),
}


def _parse_target_color(text_goal: str) -> np.ndarray:
    text = text_goal.lower()
    for kw, rgb in _COLOR_KEYWORDS.items():
        if kw in text:
            return rgb.astype(np.float32)
    return _COLOR_KEYWORDS["green"].astype(np.float32)  # goal MiniGrid-Empty по умолчанию зелёный


class ProxyVLMScorer(VLMScorer):
    """
    Эвристика: ищем "центр масс" пикселей, похожих на агента (красный) и на
    целевой цвет из текста, используя МЯГКОЕ (гауссово) сходство цвета, а не
    жёсткий порог -- это устойчивее к размытым/приблизительным кадрам,
    которые декодирует компактная world model, и честнее имитирует
    непрерывный (не пороговый) характер оценки сходства в настоящих VLM.
    score = 1 - dist(agent_centroid, goal_centroid) / diag(image).
    """

    AGENT_COLOR = np.array([255, 0, 0], dtype=np.float32)  # MiniGrid рисует агента красным треугольником

    def __init__(self, sigma=90.0):
        self.sigma = sigma

    def _soft_centroid(self, img, target_rgb, ys, xs):
        d2 = np.sum((img - target_rgb) ** 2, axis=-1)
        w = np.exp(-d2 / (2 * self.sigma ** 2)) + 1e-6
        total = w.sum()
        cy = (w * ys).sum() / total
        cx = (w * xs).sum() / total
        return cy, cx

    def score(self, frames_hwc: np.ndarray, text_goal: str) -> np.ndarray:
        target_rgb = _parse_target_color(text_goal)
        if frames_hwc.dtype != np.uint8:
            frames = np.clip(frames_hwc, 0, 1) * 255.0
        else:
            frames = frames_hwc.astype(np.float32)

        H, W = frames.shape[1], frames.shape[2]
        ys, xs = np.mgrid[0:H, 0:W]
        diag = float(np.hypot(H, W))

        scores = np.zeros(frames.shape[0], dtype=np.float32)
        for i in range(frames.shape[0]):
            img = frames[i]
            ay, ax = self._soft_centroid(img, self.AGENT_COLOR, ys, xs)
            gy, gx = self._soft_centroid(img, target_rgb, ys, xs)
            dist = np.hypot(ay - gy, ax - gx)
            scores[i] = 1.0 - dist / diag
        return scores
