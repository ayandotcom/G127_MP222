"""Settings, file hashing and the findings form, shared by every step."""
import hashlib
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_params(path=ROOT / "params.yaml"):
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def path_of(params, key):
    return ROOT / params["paths"][key]


def file_sha256(path):
    """SHA-256 of the file's raw bytes, logged in every MLflow run."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def update_findings(params, section, values):
    """Fill one top-level section of reports/findings.yaml, keeping key order."""
    target = path_of(params, "findings")
    with open(target, encoding="utf-8") as fh:
        form = yaml.safe_load(fh)
    form[section].update(values)
    with open(target, "w", encoding="utf-8") as fh:
        yaml.safe_dump(form, fh, sort_keys=False, allow_unicode=True)
