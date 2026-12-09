"""Визуализация одного эпизода в формате .npz (Урок 3).

Запуск:
    python3 visualize_episode.py dataset/demo/episode_0000.npz
    python3 visualize_episode.py dataset/demo/episode_0000.npz --steps 0 10 20 30 --out episode_frames.png
"""
import argparse

import matplotlib

matplotlib.use("Agg")  # без окна: картинка сохраняется в файл
import matplotlib.pyplot as plt
import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(description="Визуализация эпизода .npz")
    parser.add_argument("path", nargs="?", default="dataset/demo/episode_0000.npz",
                        help="Путь к .npz-файлу эпизода")
    parser.add_argument("--steps", type=int, nargs="+", default=[0, 10, 20, 30],
                        help="Номера шагов для отрисовки")
    parser.add_argument("--out", type=str, default="episode_frames.png",
                        help="Куда сохранить картинку")
    return parser.parse_args()


def main():
    args = parse_args()
    data = np.load(args.path)

    obs = data["obs"]          # (T, 84, 84, 3) uint8
    actions = data["actions"]  # (T, 8) float32
    print("keys:", list(data.keys()))
    print("obs.shape:", obs.shape, obs.dtype)
    print("actions.shape:", actions.shape, actions.dtype)
    if "dones" in data:
        print("dones.shape:", data["dones"].shape)
    if "success" in data:
        print("success:", int(data["success"]))

    # шаги за пределами эпизода отбрасываем, последний кадр добавляем для наглядности
    steps = [s for s in args.steps if s < len(obs)]
    if len(obs) - 1 not in steps:
        steps.append(len(obs) - 1)

    fig, axes = plt.subplots(1, len(steps), figsize=(3.2 * len(steps), 4.2))
    axes = np.atleast_1d(axes)
    np.set_printoptions(precision=2, suppress=True)
    for ax, step in zip(axes, steps):
        ax.imshow(obs[step])
        ax.set_title(f"step {step}")
        ax.axis("off")
        a = actions[step]
        text = "\n".join([
            "joints 1-4: " + " ".join(f"{v:+.2f}" for v in a[:4]),
            "joints 5-7: " + " ".join(f"{v:+.2f}" for v in a[4:7]),
            f"gripper: {a[7]:+.2f}",
        ])
        ax.text(0.5, -0.05, text, transform=ax.transAxes, ha="center", va="top",
                fontsize=8, family="monospace")
        print(f"step {step:3d} action: {a}")

    fig.suptitle(f"{args.path} — {len(obs)} шагов")
    fig.tight_layout()
    fig.savefig(args.out, dpi=120, bbox_inches="tight")
    print("saved:", args.out)


if __name__ == "__main__":
    main()
