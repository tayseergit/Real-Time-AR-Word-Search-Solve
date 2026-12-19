import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class PreprocessSettings:
    width: int = 640
    block_size: int = 31
    c: int = 10
    filter_name: str = "gaussian"
    kernel_size: int = 5
    bilateral_sigma: int = 75
    threshold: str = "adaptive"


def load_latest_settings(results_dir: Path) -> tuple[PreprocessSettings, Path]:
    files = list(results_dir.glob("*.json"))
    if not files:
        raise FileNotFoundError(f"No saved T1 settings in {results_dir}")
    path = max(files, key=lambda file: file.stat().st_mtime_ns)
    record = json.loads(path.read_text(encoding="utf-8"))
    settings = PreprocessSettings(**record["settings"])
    return settings, path
