"""Interpolate measured distributions of complete Mooncake batch calls."""

import json
from bisect import bisect_right
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from TokenSim.config.paths import default_data_root
from TokenSim.config.validation import integer
from TokenSim.errors import ConfigurationError

OPERATIONS = ("load_get", "save_put", "save_exists")


def _bracket(axis, value):
    high = bisect_right(axis, value)
    if high == 0 or high == len(axis):
        index = 0 if high == 0 else high - 1
        return index, index, 0.0
    low = high - 1
    if axis[low] == value:
        return low, low, 0.0
    return low, high, (value - axis[low]) / (axis[high] - axis[low])


@dataclass(frozen=True)
class OperationProfile:
    device: str
    bytes_per_key: int
    concurrency: int
    probabilities: tuple
    means: dict
    curves: dict
    sources: tuple

    @classmethod
    def load(cls, name, concurrency):
        path = Path(name)
        if path.parent == Path(".") and not path.suffix:
            path = default_data_root() / "kv_transfer" / "profiles" / f"{name}.json"
        try:
            return cls.from_dict(json.loads(path.read_text()), concurrency)
        except (ValueError, OSError, IndexError, KeyError, TypeError) as error:
            raise ConfigurationError(
                f"Invalid Mooncake operation profile {path}: {error}"
            ) from error

    @classmethod
    def from_dict(cls, data, concurrency):
        integer(concurrency, "profile_concurrency", minimum=1)
        if data["schema_version"] != 1 or not data["device"]:
            raise ValueError("expected version 1 and a device")
        stride = integer(data["bytes_per_key"], "bytes_per_key", minimum=1)
        probabilities = np.asarray(data["probabilities"], dtype=float)
        if (
            probabilities.ndim != 1
            or len(probabilities) < 2
            or not np.all(np.diff(probabilities) > 0)
            or not 0 <= probabilities[0] < probabilities[-1] <= 1
        ):
            raise ValueError("invalid latency percentiles")
        points = data["points"]
        lanes = [
            integer(row["concurrency"], "concurrency", minimum=1) for row in points
        ]
        if not lanes or lanes != sorted(set(lanes)):
            raise ValueError("expected increasing concurrency values")
        lo, hi, w = _bracket(lanes, concurrency)
        means, curves = {}, {}
        for op in OPERATIONS:
            costs = np.array([point["mean_us"][op] for point in points], dtype=float)
            if (
                costs.shape != (len(points), 2)
                or not np.isfinite(costs).all()
                or np.any(costs < 0)
                or np.any(costs.sum(axis=1) <= 0)
            ):
                raise ValueError(f"invalid {op} mean cost")
            means[op] = (((1 - w) * costs[lo] + w * costs[hi]) / 1e6).tolist()
            anchors = set()
            traces = []
            for point in points:
                matrix = np.asarray(point["curves_us"][op], dtype=float)
                if (
                    matrix.ndim != 2
                    or not len(matrix)
                    or matrix.shape[1] != len(probabilities) + 1
                    or not np.isfinite(matrix).all()
                    or np.any(matrix <= 0)
                    or np.any(np.diff(matrix[:, 0]) <= 0)
                    or np.any(np.diff(matrix[:, 1:], axis=1) < 0)
                ):
                    raise ValueError(f"invalid {op} latency curve")
                traces.append(matrix)
            for index in (lo, hi):
                anchors.update(traces[index][:, 0])
            keys = sorted(anchors)

            def project(trace):
                values = np.column_stack(
                    [np.interp(keys, trace[:, 0], column) for column in trace[:, 1:].T]
                )
                return values * np.maximum(1, np.asarray(keys) / trace[-1, 0])[:, None]

            rows = project(traces[lo])
            if lo != hi:
                rows = (1 - w) * rows + w * project(traces[hi])
            curves[op] = (keys, (rows / 1e6).tolist())
        return cls(
            data["device"],
            stride,
            concurrency,
            tuple(probabilities.tolist()),
            means,
            curves,
            tuple(points[i]["run"] for i in sorted({lo, hi})),
        )

    def seconds(self, operation, keys, quantile=None):
        """Predict the mean or draw from the single-call latency distribution."""
        if not keys:
            return 0.0
        if quantile is None:
            fixed, per_key = self.means[operation]
            return fixed + per_key * keys
        sizes, rows = self.curves[operation]
        a, b, w = _bracket(sizes, keys)
        i, j, p = _bracket(self.probabilities, quantile)
        lower = rows[a][i] * (1 - p) + rows[a][j] * p
        upper = rows[b][i] * (1 - p) + rows[b][j] * p
        return ((1 - w) * lower + w * upper) * max(1, keys / sizes[-1])
