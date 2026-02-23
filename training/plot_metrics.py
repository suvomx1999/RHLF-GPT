import os
import sys

import torch

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.append(BASE_DIR)


def load_metrics(path: str):
    if not os.path.exists(path):
        return None
    return torch.load(path, map_location="cpu")


def main() -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is not installed; install it to plot metrics")
        return

    sft = load_metrics(os.path.join(BASE_DIR, "sft_metrics.pt"))
    reward = load_metrics(os.path.join(BASE_DIR, "reward_metrics.pt"))
    ppo = load_metrics(os.path.join(BASE_DIR, "ppo_metrics.pt"))

    if sft is not None:
        plt.figure()
        losses = sft.get("losses", [])
        plt.plot(range(len(losses)), losses)
        plt.xlabel("Step")
        plt.ylabel("SFT loss")
        plt.title("SFT training loss")

    if reward is not None:
        plt.figure()
        losses = reward.get("losses", [])
        plt.plot(range(len(losses)), losses)
        plt.xlabel("Step")
        plt.ylabel("Reward model loss")
        plt.title("Reward model training loss")

    if ppo is not None:
        plt.figure()
        rewards = ppo.get("mean_rewards", [])
        kls = ppo.get("mean_kls", [])
        x = range(len(rewards))
        plt.plot(x, rewards, label="mean reward")
        if kls:
            plt.plot(x, kls, label="mean KL")
        plt.xlabel("Iteration")
        plt.title("PPO training")
        plt.legend()

    plt.show()


if __name__ == "__main__":
    main()

