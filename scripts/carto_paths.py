"""Shared input locations. Outputs always stay relative to this checkout."""
from pathlib import Path
import os


def location(name: str, default: Path) -> Path:
    value = os.environ.get("CARTO_" + name)
    if not value:
        return default
    path = Path(value)
    if not path.is_absolute():
        raise ValueError(f"CARTO_{name} must be absolute (launchers change directories)")
    return path


CARTO = Path(__file__).resolve().parents[1]
ROOT = location("ROOT", CARTO.parent)
MODELS = location("MODELS", ROOT / "models")
HF_STOCK = location("HF_STOCK", MODELS / "stock")
LLAMA_CPP = location("LLAMA_CPP", ROOT / "llama.cpp")
VIV = location("VIVISECTION", ROOT / "project-vivisection")
MRI = location("MRI", ROOT / "project-mri")
SNAP = location("SNAPSHOTS", ROOT / "project-vivisection-snapshots")
ASSAYS = location("ASSAYS", ROOT / "computational-assays")
AUDIT = location("AUDIT", ROOT / "audit")
TEMPERANCE = location("TEMPERANCE", ROOT / "project-temperance")

if __name__ == "__main__":
    for key in ("CARTO", "MODELS", "HF_STOCK", "LLAMA_CPP", "VIV", "MRI",
                "SNAP", "ASSAYS", "AUDIT", "TEMPERANCE"):
        path = globals()[key]
        print(f"{key:12} {path}" + ("" if path.is_dir() else "  [missing]"))
