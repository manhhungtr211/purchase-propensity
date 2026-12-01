"""Đường dẫn dữ liệu và kết quả của dự án, chọn giữa dữ liệu thật (``data/``) và dữ liệu mẫu (``sample_data/``).

``project_paths(sample=False)`` : ``data/raw/Dunnhumby``, ``data/processed``, ``reports/training``.
``project_paths(sample=True)``  : cùng cấu trúc dưới ``sample_data/``; kết quả ghi vào
                                  ``sample_data/reports`` để không lẫn vào registry thật.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

MARKER = "pyproject.toml"


def project_root(start: str | Path | None = None) -> Path:
    """Thư mục gần nhất (tính từ ``start`` hoặc thư mục hiện tại đi lên) có ``pyproject.toml``."""
    here = Path(start or Path.cwd()).resolve()
    for folder in (here, *here.parents):
        if (folder / MARKER).is_file():
            return folder
    raise FileNotFoundError(f"Không tìm thấy {MARKER} từ {here} trở lên")


@dataclass(frozen=True, slots=True)
class ProjectPaths:
    root: Path
    data: Path
    reports: Path

    @property
    def raw(self) -> Path:
        return self.data / "raw" / "Dunnhumby"

    @property
    def processed(self) -> Path:
        return self.data / "processed"

    @property
    def training(self) -> Path:
        return self.reports / "training"


def project_paths(sample: bool = False, root: str | Path | None = None) -> ProjectPaths:
    """Đường dẫn của dữ liệu thật hoặc dữ liệu mẫu."""
    base = Path(root) if root is not None else project_root()
    if sample:
        return ProjectPaths(base, base / "sample_data", base / "sample_data" / "reports")
    return ProjectPaths(base, base / "data", base / "reports")
