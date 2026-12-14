"""Model loading and hardware-independent transformer operations."""

from pathlib import Path

from TokenSim.config.model_catalog import ModelCatalog
from TokenSim.config.model_config import ModelSpec
from TokenSim.config.paths import default_data_root

from .operations import KVAccess, Operation, Weight, operations


class Model:
    """Public entry point for catalog names and explicit configuration files."""

    @staticmethod
    def load(source: str | Path, *, data_root: str | Path | None = None) -> ModelSpec:
        path = Path(source).expanduser()
        if path.is_file() or path.suffix.lower() in {".yaml", ".yml"}:
            return ModelCatalog().resolve(path)
        root = Path(data_root) if data_root is not None else default_data_root()
        return ModelCatalog.load(root / "models").get(str(source))


__all__ = ["KVAccess", "Model", "ModelSpec", "Operation", "Weight", "operations"]
