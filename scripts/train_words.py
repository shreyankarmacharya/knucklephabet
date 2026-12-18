"""Train a word model with CTC on the hand-only extract.

Example, the 100-clip overfit check on the local subset:

    uv run python scripts/train_words.py --data ~/Datasets/asl-fingerspelling/extract \\
        --train train_subset --limit 100 --val train_subset --val-limit 100 \\
        --dropout 0 --epochs 300 --out checkpoints/overfit
"""

import argparse
import json
import math
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import ConcatDataset, DataLoader

from dataset import Batch, Example, LengthBucketSampler, WordDataset, collate
from decode import BLANK, character_error_rate, greedy_collapse
from features import Clip, load_character_map
from models import MODELS, build_model, parameter_count


def pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def ctc_loss(
    loss_fn: nn.CTCLoss,
    log_probs: torch.Tensor,
    output_lengths: torch.Tensor,
    batch: Batch,
    device: torch.device,
) -> torch.Tensor:
    """Mean CTC loss on `device`; CTCLoss wants log_probs as (frames, clips, classes)."""
    return loss_fn(
        log_probs.transpose(0, 1).to(device),
        batch.labels.to(device),
        output_lengths.to(device),
        batch.label_lengths.to(device),
    )


def ctc_device_check(
    model: nn.Module, batch: Batch, device: torch.device, loss_fn: nn.CTCLoss
) -> torch.device:
    """Where to compute the loss: `device` if it matches CPU on this batch, else CPU."""
    if device.type == "cpu":
        return device
    batch = batch.to(device)
    log_probs, lengths = model(batch.features, batch.input_lengths)
    results = {}
    for where in (device, torch.device("cpu")):
        leaf = log_probs.detach().clone().requires_grad_(True)
        try:
            loss = ctc_loss(loss_fn, leaf, lengths, batch, where)
            loss.backward()
        except (NotImplementedError, RuntimeError) as error:
            print(f"CTC loss on {where} failed ({error}); computing the loss on CPU")
            return torch.device("cpu")
        assert leaf.grad is not None
        results[where.type] = (loss.item(), leaf.grad.cpu())
    (loss_d, grad_d), (loss_c, grad_c) = results[device.type], results["cpu"]
    gap = float((grad_d - grad_c).abs().max())
    matches = abs(loss_d - loss_c) <= 1e-4 * max(1.0, abs(loss_c)) and gap <= 1e-4
    print(
        f"CTC check on one batch: {device.type} loss {loss_d:.6f}, cpu loss {loss_c:.6f}, "
        f"largest gradient difference {gap:.2e}: "
        + (f"they match, computing the loss on {device.type}" if matches else
           "they differ, computing the loss on CPU")
    )
    return device if matches else torch.device("cpu")


def warmup_cosine(step: int, total: int, warmup_share: float = 0.05, floor: float = 0.1) -> float:
    """Learning rate multiplier: rises linearly over the first 5% of steps, then a cosine to `floor`.

    A floor above 0 keeps learning going at the end (the overfit check froze when it reached 0).
    """
    warmup = max(1, round(total * warmup_share))
    if step < warmup:
        return (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))


@torch.no_grad()
def batch_cer(log_probs: torch.Tensor, lengths: torch.Tensor, batch: Batch) -> float:
    """Greedy character error rate on one training batch, to see when the blank plateau ends."""
    best = log_probs.argmax(dim=-1).cpu()
    predictions = [greedy_collapse(best[i, :n].tolist()) for i, n in enumerate(lengths.tolist())]
    labels = batch.labels.cpu()
    references = [labels[i, : int(n)].tolist() for i, n in enumerate(batch.label_lengths.tolist())]
    return character_error_rate(predictions, references)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader[Example],
    device: torch.device,
    loss_device: torch.device,
    loss_fn: nn.CTCLoss,
) -> tuple[float, float]:
    """Mean CTC loss and greedy character error rate over the loader."""
    model.eval()
    losses: list[float] = []
    predictions: list[list[int]] = []
    references: list[list[int]] = []
    for batch in loader:
        batch = batch.to(device)
        log_probs, lengths = model(batch.features, batch.input_lengths)
        losses.append(float(ctc_loss(loss_fn, log_probs, lengths, batch, loss_device)))
        best = log_probs.argmax(dim=-1).cpu()
        for i, n in enumerate(lengths.tolist()):
            predictions.append(greedy_collapse(best[i, :n].tolist()))
            references.append(batch.labels[i, : int(batch.label_lengths[i])].tolist())
    return float(np.mean(losses)), character_error_rate(predictions, references)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, required=True, help="folder with <split>.npy and <split>_index.parquet")
    parser.add_argument("--train", nargs="+", default=["train"], help="one or more splits, joined")
    parser.add_argument("--val", default="val")
    parser.add_argument("--character-map", type=Path,
                        default=Path("~/Datasets/asl-fingerspelling/rerun/character_to_prediction_index.json"))
    parser.add_argument("--out", type=Path, default=Path("checkpoints/words"))
    parser.add_argument("--model", choices=sorted(MODELS), default="gru")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--lr-floor", type=float, default=0.1, help="final learning rate, as a share of --lr")
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--augment", action="store_true")
    parser.add_argument("--limit", type=int, help="use only the first N kept clips of each training split")
    parser.add_argument("--val-limit", type=int, help="use only the first N kept validation clips")
    parser.add_argument("--device", default="auto", help="auto, cuda, mps or cpu")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=100, help="updates between progress lines")
    parser.add_argument("--max-updates", type=int, help="stop after this many updates (timing runs)")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = pick_device(args.device)
    character_map = load_character_map(args.character_map.expanduser())
    data = args.data.expanduser()
    augment: Callable[[Clip, np.random.Generator], np.ndarray | None] | None = None
    if args.augment:
        from augment import augmented_features

        augment = augmented_features
    started = time.monotonic()
    parts = [
        WordDataset(data, split, character_map, augment=augment, seed=args.seed, limit=args.limit)
        for split in args.train
    ]
    for split, part in zip(args.train, parts):
        print(f"train ({split}): {part.report}")
    train: ConcatDataset[Example] = ConcatDataset(parts)
    feature_lengths = [n for part in parts for n in part.feature_lengths]
    val = WordDataset(data, args.val, character_map, limit=args.val_limit)
    print(f"val ({args.val}): {val.report}")
    print(f"loading took {time.monotonic() - started:.0f} s", flush=True)

    sampler = LengthBucketSampler(feature_lengths, args.batch_size, seed=args.seed)
    train_loader = DataLoader(train, batch_sampler=sampler, collate_fn=collate, num_workers=args.workers)
    val_loader = DataLoader(
        val, batch_sampler=LengthBucketSampler(val.feature_lengths, args.batch_size, shuffle=False),
        collate_fn=collate, num_workers=args.workers,
    )

    model = build_model(args.model, args.dropout).to(device)
    print(f"model {args.model}: {parameter_count(model):,} parameters, device {device}")
    loss_fn = nn.CTCLoss(blank=BLANK, zero_infinity=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = args.epochs * len(sampler)
    print(f"{len(train):,} training clips, {len(sampler):,} updates per epoch, {total_steps:,} in all")
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: warmup_cosine(s, total_steps, floor=args.lr_floor)
    )
    loss_device = ctc_device_check(model, next(iter(train_loader)), device, loss_fn)

    args.out.mkdir(parents=True, exist_ok=True)
    history: list[dict[str, float]] = []
    best_cer = math.inf
    update = 0
    started = time.monotonic()
    window_start = started
    for epoch in range(1, args.epochs + 1):
        for part in parts:
            part.set_epoch(epoch)
        sampler.set_epoch(epoch)
        model.train()
        losses: list[float] = []
        for batch in train_loader:
            if args.max_updates is not None and update == args.max_updates:
                break
            batch = batch.to(device)
            log_probs, lengths = model(batch.features, batch.input_lengths)
            loss = ctc_loss(loss_fn, log_probs, lengths, batch, loss_device)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            losses.append(loss.item())
            update += 1
            if update % args.log_every == 0:
                now = time.monotonic()
                line = (
                    f"update {update} loss {np.mean(losses[-args.log_every:]):.4g} "
                    f"batch_cer {batch_cer(log_probs, lengths, batch):.4g} "
                    f"lr {scheduler.get_last_lr()[0]:.3g} "
                    f"updates_per_s {args.log_every / (now - window_start):.3g}"
                )
                if device.type == "cuda":
                    line += f" gpu_mb {torch.cuda.max_memory_allocated() / 2**20:.0f}"
                print(line, flush=True)
                window_start = now
        val_loss, val_cer = evaluate(model, val_loader, device, loss_device, loss_fn)
        row = {
            "epoch": epoch,
            "updates": update,
            "train_loss": float(np.mean(losses)),
            "val_loss": val_loss,
            "val_cer": val_cer,
            "lr": float(scheduler.get_last_lr()[0]),
            "minutes": (time.monotonic() - started) / 60,
        }
        history.append(row)
        print(" ".join(f"{k} {v:.4g}" for k, v in row.items()), flush=True)
        settings = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
        state = {"model": model.state_dict(), "args": settings, "epoch": epoch, "val_cer": val_cer}
        torch.save(state, args.out / "last.pt")
        if val_cer < best_cer:
            best_cer = val_cer
            torch.save(state, args.out / "best.pt")
        (args.out / "history.json").write_text(json.dumps(history, indent=1))
        if args.max_updates is not None and update == args.max_updates:
            break
    print(f"best val CER {best_cer:.4f}; {(time.monotonic() - started) / 60:.1f} minutes")


if __name__ == "__main__":
    main()
