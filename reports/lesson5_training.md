# Обучение BC-моделей

## train_step

Шаг обучения в `code/train_bc.py`: обнуление градиентов, прямой проход, MSE между предсказанием и действием эксперта, обратный проход, шаг оптимизатора. Возвращается `loss.item()`.

```python
optimizer.zero_grad()
pred = model(obs_batch)
loss = nn.functional.mse_loss(pred, action_batch)
loss.backward()
optimizer.step()
return loss.item()
```

Тест `pytest tests/test_train_step.py`: 2 passed.

## Чекпоинты

Модели `bc_1k` и `bc_10k` — готовые чекпоинты курса. Чекпоинты (`best.pt`, `last.pt`) и логи TensorBoard взяты из артефактов курса — того набора, который раздаёт команда из README:

```bash
python3 scripts/download_artifacts.py --checkpoints bc_1k bc_10k
```

Файлы лежат в `logs/<exp>/checkpoints/`, логи TensorBoard — в `logs/<exp>/`. Для rollout используется `best.pt`.

Конфигурация, с которой обучены эти модели (по README курса: 100 эпох, batch 64, lr 1e-4, `train_bc.py` из этого репозитория):

```bash
python3 train_bc.py --train_dir dataset/train_1k  --eval_dir dataset/eval --exp_name bc_1k  --epochs 100 --batch_size 64 --lr 1e-4
python3 train_bc.py --train_dir dataset/train_10k --eval_dir dataset/eval --exp_name bc_10k --epochs 100 --batch_size 64 --lr 1e-4
```

Значения loss ниже взяты из логов TensorBoard этих чекпоинтов.

## Сводная таблица loss

Источник — логи TensorBoard из артефактов курса.

| Метрика | bc_1k | bc_10k |
|---|---|---|
| Финальный train loss (эпоха 100) | 0.0017 | 0.0017 |
| Финальный eval loss (эпоха 100) | 0.0344 | 0.0182 |
| Лучший eval loss | 0.0340 | 0.0181 |
| Эпоха лучшего eval loss | 92 | 97 |
| Отношение финального eval loss к лучшему | 1.01 | 1.01 |

## Кривые loss

Графики `train/loss` и `eval/loss`: `screenshots/lesson5_05_tensorboard_losses.png` (сглаживание EMA 0.6, построены по логам TensorBoard из артефактов курса).

- bc_1k: Train loss падает с 0.1359 на первой эпохе до 0.0017 на сотой. Eval loss снижается с 0.0782 до 0.0344, лучшее значение — 0.0340 на эпохе 92. После 50-й эпохи eval loss снижается медленно (0.0376 → 0.0344) и выходит на плато, роста нет: финальный eval выше лучшего в 1.01 раза. К концу обучения eval loss примерно в 20 раз выше train loss.
- bc_10k: Train loss падает с 0.0627 до 0.0017, eval loss — с 0.0383 до 0.0182, лучшее значение — 0.0181 на эпохе 97. К 20-й эпохе eval loss около 0.021, дальше он медленно снижается; роста нет, финальный eval выше лучшего в 1.01 раза. Eval loss примерно в 10 раз выше train loss.
- сравнение: отношение лучших eval loss bc_1k/bc_10k = 1.88; конечный train loss у моделей одинаков (около 0.0017), а eval loss у bc_10k вдвое ниже. Больше данных не улучшает подгонку под train, а уменьшает разрыв между train и eval, то есть модель лучше обобщает на новые эпизоды.

## Гипотеза о rollout

Гипотеза формулируется по кривым loss.

Ожидание курса: `bc_10k` обычно лучше `bc_1k` и по eval loss, и по SR; для инференса берут `best.pt`, а не `last.pt`, если модель переобучилась.

Наша гипотеза: bc_10k с чекпоинтом `best.pt` даст более высокий SR, чем bc_1k. Eval loss у неё примерно вдвое ниже, а разрыв между train и eval вдвое меньше, поэтому она точнее предсказывает действия на новых расстановках куба; из-за накопления ошибок за эпизод разница в SR может оказаться заметнее, чем разница в loss. `best.pt` и `last.pt` почти не должны различаться: eval loss к концу обучения не растёт, лучшие эпохи (92 и 97 из 100) близки к последней. RL expert, скорее всего, окажется выше обеих BC-моделей, так как видит privileged state, а не изображение.
