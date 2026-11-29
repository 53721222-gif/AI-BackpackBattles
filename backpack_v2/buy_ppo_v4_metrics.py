import numpy as np
from backpack_v2.buy_ppo_v3_metrics import metrics as base_metrics,action_audit,promotion_status

def metrics(rows):
    result=base_metrics(rows);result.update(mean_rank_return=float(np.mean([r['reward'] for r in rows])),mean_terminal_bonus=float(np.mean([r['terminal_bonus'] for r in rows])),mean_forward_total_s=float(np.mean([r['forward_mean_ms']*r['decisions']/1000 for r in rows])))
    return result
