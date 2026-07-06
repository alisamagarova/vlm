# world-model + VLM-scorer demo (MiniGrid)

Небольшой демо-проект: RSSM world model (в стиле PlaNet/Dreamer) + скоринг
воображаемых кадров текстовой VLM-целью + MPC-планирование (CEM), сравнение
с двумя baseline'ами (random, world model без VLM).

**Главный результат:** VLM-скоринг imagined rollout'ов даёт success rate
0.52 против 0.20 у random и 0.20 у world-model-без-VLM (25 эпизодов,
фиксированные seed'ы). Полный отчёт с графиками, GIF-примерами и разбором
failure mode'ов: [`report/REPORT.md`](report/REPORT.md) /
[`report/report.pdf`](report/report.pdf).

⚠️ **Честная оговорка:** в песочнице, где готовилось демо, нет доступа к
`huggingface.co`, поэтому реальную предобученную VLM (CLIP) скачать было
нельзя. Все числа получены с прозрачно помеченной эвристикой-заглушкой
(`ProxyVLMScorer` в `src/vlm_scorer.py`); там же лежит полностью рабочий
`ClipVLMScorer` для среды с доступом к интернету/GPU. Подробности — в
отчёте, §2.

## Структура

```
src/
  env_wrapper.py   -- обёртка над MiniGrid-Empty-6x6-v0 (RGB 48x48)
  world_model.py   -- RSSM: encoder/decoder, GRU-переход, обучение
  vlm_scorer.py     -- VLMScorer интерфейс: ClipVLMScorer + ProxyVLMScorer
  planners.py       -- RandomShootingPlanner, CEMPlanner (imagined rollouts)
  baselines.py      -- RandomAgent, WorldModelAgent (reward / vlm objective)
  train.py          -- сбор данных + обучение world model
  evaluate.py        -- прогон 3 методов на фиксированных seed'ах, GIF'ы
report/
  REPORT.md, report.pdf  -- отчёт с результатами и обсуждением
results/
  rssm.pt            -- обученный чекпоинт world model
  results.json        -- сырые результаты оценки (success/return по эпизодам)
  comparison_chart.png, recon_quality.png -- графики для отчёта
  gifs/              -- примеры эпизодов (по 2 GIF на метод)
```

## Установка

```bash
pip install -r requirements.txt
```

## Запуск с нуля

```bash
cd src
# 1) собрать данные случайной политикой и обучить world model (~4-5 минут на CPU)
python3 train.py --n-episodes 100 --n-epochs 50 --out ../results/rssm.pt

# 2) прогнать все три метода на 25 эпизодах (фикс. seed'ы), сохранить результаты и GIF'ы
python3 evaluate.py --n-episodes 25 --max-steps 30 \
    --out ../results/results.json --gif-dir ../results/gifs

# (опционально, если долго на одном вызове -- можно по отдельности:)
python3 evaluate.py --method random --n-episodes 25 --max-steps 30 --out ../results/results.json --gif-dir ../results/gifs
python3 evaluate.py --method world_model_reward --n-episodes 25 --max-steps 30 --out ../results/results.json --gif-dir ../results/gifs
python3 evaluate.py --method world_model_vlm --n-episodes 25 --max-steps 30 --out ../results/results.json --gif-dir ../results/gifs
```

## Пересобрать PDF-отчёт

```bash
cd report
pandoc REPORT.md -o report.pdf --pdf-engine=wkhtmltopdf --resource-path=.:..
```
(на системах с рабочим `lmodern` можно использовать `--pdf-engine=xelatex`
для более качественной типографики).
