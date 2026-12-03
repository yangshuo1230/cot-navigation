'__COT_PRIVATE_TEXT_00000__'

from __future__ import annotations

import numpy as np
from numpy.random import Generator, PCG64


class IndexSampler:
    def __init__(self, n_items: int, batch_size: int, seed: int):
        if n_items < 1:
            raise ValueError("sampler requires at least one item")
        if batch_size < 1:
            raise ValueError("batch_size")
        self.n_items = int(n_items)
        self.batch_size = int(batch_size)
        self.rng = Generator(PCG64(int(seed)))
        self.epoch = 0
        self.cursor = 0
        self.order = self.rng.permutation(self.n_items)

    def next(self) -> list[int]:
        return self.take(self.batch_size)

    def take(self, count: int) -> list[int]:
        """Draw a quota without throwing away unconsumed items in an epoch."""
        if count < 0:
            raise ValueError("count must be nonnegative")
        picked: list[int] = []
        while len(picked) < count:
            if self.cursor >= self.n_items:
                self.epoch += 1
                self.order = self.rng.permutation(self.n_items)
                self.cursor = 0
            take = min(count - len(picked), self.n_items - self.cursor)
            picked.extend(int(i) for i in self.order[self.cursor : self.cursor + take].tolist())
            self.cursor += take
        return picked

    def state_dict(self) -> dict:
        return {
            "epoch": self.epoch,
            "cursor": self.cursor,
            "order": np.asarray(self.order, dtype=np.int64),
            "rng": self.rng.bit_generator.state,
            "n_items": self.n_items,
            "batch_size": self.batch_size,
        }

    def load_state_dict(self, state: dict) -> None:
        if int(state["n_items"]) != self.n_items or int(state["batch_size"]) != self.batch_size:
            raise ValueError("sampler shape does not match the checkpoint")
        self.epoch = int(state["epoch"])
        self.cursor = int(state["cursor"])
        self.order = np.asarray(state["order"], dtype=np.int64)
        self.rng.bit_generator.state = state["rng"]


class FixedQuerySampler:
    '__COT_PRIVATE_TEXT_00001__'

    def __init__(self, distances, labels, batch_size, seed, one_hop_fraction=0.0, balance_labels=False):
        self.batch_size = int(batch_size)
        self.fraction = float(one_hop_fraction)
        self.balance_labels = bool(balance_labels)
        self.step = 0
        self.rng = Generator(PCG64(seed + 101))
        self.groups, self.samplers = {}, {}
        distances, labels = np.asarray(distances), np.asarray(labels)
        for hop, enabled in (("one", self.fraction > 0), ("multi", True)):
            if not enabled:
                continue
            mask = distances == 1 if hop == "one" else distances >= 2
            for label in ((0, 1) if self.balance_labels else (-1,)):
                key = f"{hop}/{label}"
                ids = np.flatnonzero(mask & (labels == label if label >= 0 else True))
                if not len(ids):
                    raise ValueError(f"empty training query stratum {key}; change data/sampling configuration")
                self.groups[key] = ids
                self.samplers[key] = IndexSampler(len(ids), batch_size, seed + 200 + len(self.groups))

    def next(self):
        # Cumulative rounding realizes fractional quotas without a long-run
        # bias even when fraction * batch_size is not an integer.
        one = int((self.step + 1) * self.batch_size * self.fraction + 1e-9) - int(
            self.step * self.batch_size * self.fraction + 1e-9)
        picked = []
        for hop, count in (("one", one), ("multi", self.batch_size - one)):
            if not count:
                continue
            quotas = { -1: count }
            if self.balance_labels:
                extra = self.step % 2
                quotas = {0: count // 2 + int(count % 2 and extra == 0),
                          1: count // 2 + int(count % 2 and extra == 1)}
            for label, quota in quotas.items():
                key = f"{hop}/{label}"
                local = self.samplers[key].take(quota)
                picked.extend(self.groups[key][local].tolist())
        self.step += 1
        return self.rng.permutation(picked).tolist()

    def state_dict(self):
        return {"kind": "fixed_query_v1", "step": self.step, "batch_size": self.batch_size,
                "fraction": self.fraction, "balance_labels": self.balance_labels,
                "rng": self.rng.bit_generator.state,
                "groups": {k: v.tolist() for k, v in self.groups.items()},
                "samplers": {k: v.state_dict() for k, v in self.samplers.items()}}

    def load_state_dict(self, state):
        expected = self.state_dict()
        for key in ("kind", "batch_size", "fraction", "balance_labels", "groups"):
            if state.get(key) != expected[key]:
                raise ValueError(f"query sampler resume mismatch: {key}")
        self.step = int(state["step"])
        self.rng.bit_generator.state = state["rng"]
        for key, sampler in self.samplers.items():
            sampler.load_state_dict(state["samplers"][key])

