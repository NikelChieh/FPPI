"""Single-device Ultralytics train loader with an explicit per-run generator seed.

Mirrors the pinned fork's build_dataloader for rank -1. Validation retains the
upstream loader. This module does not change the installed Ultralytics package.
"""
from __future__ import annotations

import os

import torch


def loader_seed(base: int, seed: int) -> int:
    if not isinstance(base, int) or not isinstance(seed, int) or seed < 0:
        raise ValueError("Loader base and nonnegative run seed must be integers")
    value = base + seed - 1  # pinned fork uses RANK=-1 for this single-device protocol
    if not 0 <= value < 2**64:
        raise ValueError("Loader seed is outside torch.Generator range")
    return value


def build_seeded_train_loader(dataset, batch: int, workers: int, seed: int,
                              base: int, *, drop_last: bool = False):
    from ultralytics.data.build import InfiniteDataLoader, seed_worker
    from ultralytics.utils import RANK

    if RANK != -1:
        raise RuntimeError("This seed-controlled protocol supports one device only")
    if batch < 1 or workers < 0 or len(dataset) < 1:
        raise ValueError("Invalid dataset, batch, or worker count")
    batch = min(batch, len(dataset))
    devices = torch.cuda.device_count()
    num_workers = min((os.cpu_count() or 1) // max(devices, 1), workers)
    generator = torch.Generator().manual_seed(loader_seed(base, seed))
    return InfiniteDataLoader(
        dataset=dataset,
        batch_size=batch,
        shuffle=True,
        num_workers=num_workers,
        sampler=None,
        prefetch_factor=4 if num_workers > 0 else None,
        pin_memory=devices > 0,
        collate_fn=getattr(dataset, "collate_fn", None),
        worker_init_fn=seed_worker,
        generator=generator,
        drop_last=drop_last and len(dataset) % batch != 0,
    )
