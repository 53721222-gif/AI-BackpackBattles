"""MPS/CPU supervised warm start and resumable local training."""
from __future__ import annotations

import json
import random
from pathlib import Path

try:
    import torch
    import torch.nn.functional as F
except ImportError as exc:
    raise RuntimeError("训练需要 PyTorch。请运行 `python -m pip install -r backpack_ai/requirements.txt`") from exc

from .model import LayoutPolicy, save_checkpoint


def device_for(requested="auto"):
    if requested != "auto":
        if requested == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("PyTorch MPS 不可用")
        return torch.device(requested)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _record_offsets(path, split="train"):
    offsets = []
    with Path(path).open("rb") as f:
        while True:
            pos = f.tell()
            line = f.readline()
            if not line: break
            if line.strip():
                try:
                    if json.loads(line).get("split") == split:
                        offsets.append(pos)
                except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                    raise ValueError(f"训练缓存第 {len(offsets) + 1} 条附近不是有效 JSON") from exc
    return offsets


def _read_batch(path, offsets, start, batch_size, item_count, rng, augment=True):
    rows = []
    with Path(path).open("r", encoding="utf-8") as f:
        for off in offsets[start:start + batch_size]:
            f.seek(off)
            rows.append(json.loads(f.readline()))
    max_n = max(len(x["items"]) for x in rows)
    ids = torch.zeros((len(rows), max_n), dtype=torch.long)
    targets = torch.full((len(rows), max_n), -100, dtype=torch.long)
    play = torch.zeros((len(rows), max_n), dtype=torch.float32)
    chars, rounds = [], []
    for bi, row in enumerate(rows):
        coords = row["targets"]
        # Translation augmentation is accepted only when all translated anchors remain
        # within the board. It preserves every local star relation and item orientation.
        dr = dc = 0
        if augment and rng.random() < 0.65:
            dr, dc = rng.randint(-2, 2), rng.randint(-2, 2)
            if any(not all(0 <= r + dr + y < 7 and 0 <= c + dc + x < 9
                           for x, y in shape)
                   for (r, c, _), shape in zip(coords, row["shapes"])):
                dr = dc = 0
        for j, (item_idx, (r, c, rot)) in enumerate(zip(row["items"], coords)):
            ids[bi, j] = item_idx
            targets[bi, j] = ((r + dr) * 9 + (c + dc)) * 4 + rot
            play[bi, j] = 1.0
        chars.append(int(row["class"]))
        rounds.append(float(row["round"]) / 20.0)
    return ids, torch.tensor(chars), torch.tensor(rounds), targets, play


def train(cache, checkpoint, item_to_idx, *, epochs=20, batch_size=128,
          device="auto", seed=11, resume=False, checkpoint_every=1):
    torch.manual_seed(seed)
    rng = random.Random(seed)
    device = device_for(device)
    model = LayoutPolicy(len(item_to_idx)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
    start_epoch = 0
    if resume and Path(checkpoint).exists():
        state = torch.load(checkpoint, map_location=device, weights_only=False)
        if state.get("item_to_idx") != item_to_idx:
            raise ValueError("检查点物品字典与当前资产不一致")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        start_epoch = int(state["epoch"])
    offsets = _record_offsets(cache, "train")
    validation_offsets = _record_offsets(cache, "validation")
    if not offsets:
        raise ValueError("训练缓存中没有 train 样本")
    coords = torch.tensor([[(c / 4.0) - 1, (r / 3.0) - 1]
                           for r in range(7) for c in range(9)], dtype=torch.float32)
    for epoch in range(start_epoch, start_epoch + epochs):
        rng.shuffle(offsets)
        model.train()
        losses, correct, count = 0.0, 0, 0
        for start in range(0, len(offsets), batch_size):
            batch = _read_batch(cache, offsets, start, batch_size, len(item_to_idx), rng)
            ids, chars, rounds, targets, play = [x.to(device) for x in batch]
            logits, play_logits, mask = model(ids, chars, rounds, coords.to(device))
            flat_logits = logits.reshape(-1, 63 * 4)
            flat_targets = targets.reshape(-1)
            valid = flat_targets.ne(-100)
            loss_place = F.cross_entropy(flat_logits[valid], flat_targets[valid])
            loss_play = F.binary_cross_entropy_with_logits(play_logits[~mask],
                                                            play[~mask])
            loss = loss_place
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses += float(loss.detach())
            correct += int((flat_logits[valid].argmax(-1) == flat_targets[valid]).sum())
            count += int(valid.sum())
        if (epoch + 1) % checkpoint_every == 0:
            Path(checkpoint).parent.mkdir(parents=True, exist_ok=True)
            save_checkpoint(checkpoint, model, optimizer, epoch + 1, item_to_idx,
                            {name: i + 1 for i, name in enumerate(
                                ["Ranger", "Reaper", "Berserker", "Pyromancer", "Mage", "Adventurer", "Engineer"])},
                            {"device": str(device), "train_examples": len(offsets),
                             "validation_examples": len(validation_offsets),
                             "place_accuracy": correct / max(count, 1)})
        validation = {"loss": None, "placement_accuracy": None}
        if validation_offsets:
            model.eval()
            val_loss = 0.0
            val_correct = val_count = val_batches = 0
            with torch.no_grad():
                for start in range(0, len(validation_offsets), batch_size):
                    batch = _read_batch(cache, validation_offsets, start, batch_size,
                                        len(item_to_idx), rng, augment=False)
                    ids, chars, rounds, targets, play = [x.to(device) for x in batch]
                    logits, play_logits, mask = model(ids, chars, rounds, coords.to(device))
                    flat_logits = logits.reshape(-1, 63 * 4)
                    flat_targets = targets.reshape(-1)
                    valid = flat_targets.ne(-100)
                    val_loss += float(F.cross_entropy(flat_logits[valid], flat_targets[valid]))
                    val_correct += int((flat_logits[valid].argmax(-1) == flat_targets[valid]).sum())
                    val_count += int(valid.sum())
                    val_batches += 1
            validation = {"loss": val_loss / max(1, val_batches),
                          "placement_accuracy": val_correct / max(1, val_count)}
            model.train()
        print(json.dumps({"epoch": epoch + 1, "loss": losses / max(1, (len(offsets)+batch_size-1)//batch_size),
                          "placement_accuracy": correct / max(count, 1),
                          "validation": validation, "device": str(device)},
                         ensure_ascii=False), flush=True)
    return model
