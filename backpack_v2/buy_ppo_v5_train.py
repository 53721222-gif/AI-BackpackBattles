"""Same rank reward/round-aware GAE; only the scheduled learning rate changes."""
from backpack_v2.buy_ppo_v4_train import Config, update, advantages, terminal_reward


def config_at(update_number, total):
    progress = (update_number - 1) / max(1, total - 1)
    return Config(learning_rate=8e-5 + (2e-5 - 8e-5) * progress,
                  entropy_coef=.010 + (.004 - .010) * progress)
