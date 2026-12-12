"""Repository data locations with one optional public override."""

import os
from pathlib import Path
import shutil


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


def get_data_root():
    return Path(os.environ.get("SSM_DATA_ROOT", "data")).expanduser()


def get_glue_root(task):
    return get_data_root() / "glue" / task


def get_dart_root():
    return get_data_root() / "dart" / "raw" / "v1.1.1"


def get_samsum_root():
    return get_data_root() / "samsum"


def get_spider_root():
    return get_data_root() / "xlangai_spider" / "spider"


def public_record_path(value):
    """Return a reproducible path label without recording a user directory."""
    if value is None:
        return None
    path = Path(value)
    if not path.is_absolute():
        try:
            (REPOSITORY_ROOT / path).resolve().relative_to(REPOSITORY_ROOT)
        except ValueError:
            return path.name
        return path.as_posix()
    try:
        return path.resolve().relative_to(REPOSITORY_ROOT).as_posix()
    except ValueError:
        return path.name


def clear_release_output_dir(value):
    """Remove one explicit run directory, restricted to repository outputs/."""
    path = Path(value)
    target = path.resolve() if path.is_absolute() else (REPOSITORY_ROOT / path).resolve()
    output_root = (REPOSITORY_ROOT / "outputs").resolve()
    if target == output_root or output_root not in target.parents:
        raise ValueError("Overwrite is restricted to a run directory below outputs/.")
    if target.exists():
        shutil.rmtree(target)
