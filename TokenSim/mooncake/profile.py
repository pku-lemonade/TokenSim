"""Mean duration of a complete Mooncake call at the configured concurrency."""

import json
from bisect import bisect_left
from dataclasses import dataclass
from pathlib import Path

from TokenSim.config.paths import default_data_root
from TokenSim.config.validation import integer, number
from TokenSim.errors import ConfigurationError

OPERATIONS = ("load_get", "save_put", "save_exists")


@dataclass(frozen=True)
class OperationProfile:
    device: str
    bytes_per_key: int
    concurrency: int
    means: dict
    sources: tuple

    @classmethod
    def load(cls, name, concurrency):
        path = Path(name)
        if path.parent == Path(".") and not path.suffix:
            path = default_data_root() / "kv_transfer" / "profiles" / f"{name}.json"
        try:
            return cls.from_dict(json.loads(path.read_text()), concurrency)
        except (ValueError, OSError, KeyError, TypeError) as error:
            raise ConfigurationError(
                f"Invalid Mooncake operation profile {path}: {error}"
            ) from error

    @classmethod
    def from_dict(cls, data, concurrency):
        integer(concurrency, "profile_concurrency", minimum=1)
        if data["schema_version"] != 1 or not data["device"]:
            raise ValueError("expected version 1 and a device")
        stride = integer(data["bytes_per_key"], "bytes_per_key", minimum=1)
        points = data["points"]
        lanes = [integer(p["concurrency"], "concurrency", minimum=1) for p in points]
        if not lanes or lanes != sorted(set(lanes)):
            raise ValueError("expected increasing concurrency values")

        # Use the nearest measured endpoint outside the fit range.
        hi = min(bisect_left(lanes, concurrency), len(lanes) - 1)
        lo = hi - 1 if hi and concurrency < lanes[hi] else hi
        weight = (concurrency - lanes[lo]) / (lanes[hi] - lanes[lo]) if hi != lo else 0
        means = {}
        for op in OPERATIONS:
            costs = [p["mean_us"][op] for p in points]
            for fixed, per_key in costs:
                if number(fixed, op) + number(per_key, op) == 0:
                    raise ValueError(f"zero {op} cost")
            means[op] = tuple(
                ((1 - weight) * a + weight * b) / 1e6
                for a, b in zip(costs[lo], costs[hi])
            )
        sources = tuple(p["run"] for p in points[lo : hi + 1])
        return cls(data["device"], stride, concurrency, means, sources)

    def seconds(self, operation, keys):
        fixed, per_key = self.means[operation]
        return fixed + per_key * keys if keys else 0.0
