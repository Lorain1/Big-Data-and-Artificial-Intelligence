"""Private-history safeguards shared by the historical submission entry point.

This module contains no course data and no prediction code.  The public release
can import it, but historical files are accessed only when the historical entry
point is explicitly run with ``COURSE_STOCK_HISTORY_DATA`` set.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path


_ENVIRONMENT_VARIABLE = "COURSE_STOCK_HISTORY_DATA"
_MANIFEST = Path("stability_experiment/results/reproducibility_check.json")
_EXPECTED_PROTECTED_FILE_COUNT = 29


def _inside(root: Path, candidate: Path) -> Path:
    """Resolve *candidate* and reject paths outside the supplied private root."""

    root = root.resolve()
    candidate = candidate.resolve()
    if not candidate.is_relative_to(root):
        raise ValueError(f"历史文件路径越界: {candidate}")
    return candidate


def private_root_from_environment() -> Path:
    """Return the caller-supplied private data root.

    There is deliberately no repository-relative fallback: a public checkout
    must not guess or read a neighbouring private course-data directory.
    """

    value = os.environ.get(_ENVIRONMENT_VARIABLE)
    if not value:
        raise RuntimeError(
            f"历史模式需要设置环境变量 {_ENVIRONMENT_VARIABLE}，"
            "公开代码不会自动搜索或读取私有数据。"
        )
    root = Path(value).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"历史数据根目录不存在: {root}")
    for required in ("baseline_experiment", "targeted_experiment", "stability_experiment"):
        if not (root / required).is_dir():
            raise FileNotFoundError(f"历史数据根目录缺少目录: {root / required}")
    return root


def mapped_legacy_path(path: str | os.PathLike[str], root: Path) -> Path:
    """Map an old absolute Windows path into the caller-supplied data root.

    The frozen manifest stores paths from the original ``第三次作业`` checkout.
    Only the path suffix below that experiment directory is retained; no path
    outside *root* can be returned.
    """

    raw = str(path)
    marker = "第三次作业"
    if marker in raw:
        suffix = raw.split(marker, 1)[1].lstrip("\\/")
        relative = Path(*suffix.replace("\\", "/").split("/"))
    else:
        relative = Path(raw)
        if relative.is_absolute():
            raise ValueError(f"无法映射历史路径: {raw}")
    if any(part in {"", ".", ".."} for part in relative.parts):
        raise ValueError(f"历史路径包含非法片段: {raw}")
    return _inside(Path(root), Path(root) / relative)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_history(root: Path) -> None:
    """Verify the frozen 29-file historical integrity manifest.

    The manifest is part of the private history tree.  Every listed file must
    exist below *root* and match its recorded SHA256.  No check is removed for
    public execution; this function is called only by the historical entry
    point after the caller explicitly supplies the private root.
    """

    root = Path(root).resolve()
    manifest_path = _inside(root, root / _MANIFEST)
    if not manifest_path.is_file():
        raise FileNotFoundError(f"历史完整性清单不存在: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    protected = manifest.get("prior_file_sha256")
    if not isinstance(protected, dict) or len(protected) != _EXPECTED_PROTECTED_FILE_COUNT:
        raise ValueError(
            f"历史完整性清单必须包含 {_EXPECTED_PROTECTED_FILE_COUNT} 项，"
            f"实际为 {len(protected) if isinstance(protected, dict) else 0} 项"
        )
    for legacy_path, expected in protected.items():
        candidate = mapped_legacy_path(legacy_path, root)
        if not candidate.is_file():
            raise FileNotFoundError(f"历史完整性文件不存在: {candidate}")
        actual = _sha256(candidate)
        if actual != expected:
            raise RuntimeError(
                f"历史完整性校验失败: {candidate} (expected {expected}, got {actual})"
            )
