"""Versioned linear entropy schedule; raw environment rewards remain win-only."""
from backpack_v2.buy_ppo_train import PPOConfig
from dataclasses import replace

def entropy_at(update_index,total_updates,start=.02,end=.005):
    if not 1<=update_index<=total_updates:raise ValueError('Invalid absolute PPO update')
    progress=(update_index-1)/max(1,total_updates-1)
    return start+(end-start)*progress

def config_at(update_index,total_updates):
    return replace(PPOConfig(),minibatch=512,entropy_coef=entropy_at(update_index,total_updates))
