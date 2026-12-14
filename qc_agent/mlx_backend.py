"""Optional unadapted MLX model loader."""
from pathlib import Path

def load_mlx(path: str, *, adapter: Path | None = None):
    from mlx_lm import load

    model_dir = Path(path)
    if not model_dir.is_dir():
        raise ValueError("MLX inference requires a local model snapshot directory")
    return load(str(model_dir), adapter_path=str(adapter) if adapter else None)
