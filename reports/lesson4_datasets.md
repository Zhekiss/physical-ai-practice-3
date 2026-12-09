# Сбор датасетов

В `code/collect_data.py` дописаны две части `LeRobotWriter`:

- `features` — схема датасета: `observation.state` (8 значений, float32), `action` (8 значений, float32), `observation.images.front` (видео 84×84×3);
- `frame` — словарь одного шага: состояние и действие в float32, кадр в uint8 и текст задачи «Pick up the cube and place it in the target».

Тест `pytest tests/test_lerobot_writer.py`: 2 passed. Все тесты репозитория: 10 passed.

Пробный датасет `test_5` (seed 42, `--only_success`, формат LeRobot) проверен через API LeRobot: 5 эпизодов, 245 кадров, fps 20; кадр приходит как тензор (3, 84, 84) float32, действие — (8,) float32.

## Итоговые датасеты

| Датасет | seed | Эпизоды | Кадры | fps | Откуда |
|---|---|---|---|---|---|
| test_5 | 42 | 5 | 245 | 20 | собран локально |
| train_1k | 42 | 1000 | 44 895 | 20 | собран локально: SR опорной политики 99.1%, 1009 попыток, средняя длина 45, 6292 с |
| eval | 100 | 200 | 9686 | 20 | собран локально командой урока 4: эпизодов по логу сбора 200, попыток 203, SR опорной политики 98.5%, средняя длина 48, время 1342 с |
| train_10k | 43 | 10 000 | 456 149 | 20 | готовый датасет курса (Яндекс Диск) |

Команда сбора `eval`:

```bash
python3 collect_data.py --checkpoint checkpoints/rl_expert.pt --num_episodes 200 --save_dir dataset/eval --seed 100 --format lerobot --only_success
```

У train и eval разные seed (42 и 100), поэтому начальные расстановки куба не совпадают. В датасет записываются только успешные эпизоды (`--only_success`).
