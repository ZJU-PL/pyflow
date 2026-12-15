"""Conservative source-import evidence for dependency vulnerability triage."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Iterator, Mapping

from packaging.utils import canonicalize_name

from pyflow.frontend.file_selection import discover_python_files
from pyflow.frontend.resolution import imported_top_level_names
from pyflow.frontend.source import read_python_source
from pyflow.language.modules import DEFAULT_IGNORED_DIRS

from .input_safety import load_json_file
from .models import SupplyChainFinding, SupplyChainScan

_COMMON_IMPORT_NAMES = {
    "apache-airflow": {"airflow"},
    "attrs": {"attr", "attrs"},
    "azure-core": {"azure"},
    "azure-identity": {"azure"},
    "azure-storage-blob": {"azure"},
    "beautifulsoup4": {"bs4"},
    "djangorestframework": {"rest_framework"},
    "dnspython": {"dns"},
    "faiss-cpu": {"faiss"},
    "faiss-gpu": {"faiss"},
    "google-api-python-client": {"googleapiclient"},
    "google-auth": {"google"},
    "google-cloud-core": {"google"},
    "google-cloud-storage": {"google"},
    "grpcio": {"grpc"},
    "hydra-core": {"hydra"},
    "msgpack-python": {"msgpack"},
    "mysqlclient": {"MySQLdb"},
    "opencv-contrib-python": {"cv2"},
    "opencv-contrib-python-headless": {"cv2"},
    "opencv-python": {"cv2"},
    "opencv-python-headless": {"cv2"},
    "paho-mqtt": {"paho"},
    "pillow": {"PIL"},
    "protobuf": {"google"},
    "psycopg2-binary": {"psycopg2"},
    "pydub": {"pydub"},
    "pygithub": {"github"},
    "pyjwt": {"jwt"},
    "pyopenssl": {"OpenSSL"},
    "pypdf": {"pypdf"},
    "pypdf2": {"PyPDF2", "pypdf2"},
    "pyserial": {"serial"},
    "python-dateutil": {"dateutil"},
    "python-docx": {"docx"},
    "python-dotenv": {"dotenv"},
    "python-jose": {"jose"},
    "python-levenshtein": {"Levenshtein", "levenshtein"},
    "python-magic": {"magic"},
    "python-multipart": {"multipart"},
    "python-pptx": {"pptx"},
    "pyusb": {"usb"},
    "pyyaml": {"yaml"},
    "ruamel-yaml": {"ruamel"},
    "scikit-image": {"skimage"},
    "scikit-learn": {"sklearn"},
    "setuptools": {"pkg_resources", "setuptools"},
    "typing-extensions": {"typing_extensions"},
    "websocket-client": {"websocket"},
}


def analyze_reachability(
    scan: SupplyChainScan,
    roots: Iterable[str | Path],
    *,
    import_map: Mapping[str, Iterable[str]] | None = None,
    max_files: int = 20_000,
    max_file_size: int = 5 * 1024 * 1024,
) -> tuple[frozenset[str], tuple[SupplyChainFinding, ...]]:
    """Return component refs with observed imports, closed over dependency edges.

    Absence from the returned set is only a lack of evidence.  Callers must not
    treat it as proof that vulnerable code is unreachable.
    """

    findings: list[SupplyChainFinding] = []
    imports: set[str] = set()
    files_seen = 0
    for source in _python_files(roots):
        files_seen += 1
        if files_seen > max_files:
            findings.append(
                SupplyChainFinding(
                    kind="reachability-file-limit",
                    message="Source reachability analysis exceeded its file limit",
                    location=str(source),
                    severity="MEDIUM",
                    details={"limit": max_files},
                )
            )
            break
        try:
            if source.stat().st_size > max_file_size:
                continue
            source_text = read_python_source(source)
            imports.update(
                imported_top_level_names(
                    source_text,
                    source,
                    include_dynamic=True,
                    raise_on_error=True,
                )
            )
        except (OSError, UnicodeError, SyntaxError, ValueError) as exc:
            findings.append(
                SupplyChainFinding(
                    kind="reachability-source-error",
                    message="Source file could not be inspected for imports",
                    location=str(source),
                    severity="LOW",
                    details={"error": str(exc)},
                )
            )
            continue

    modules_by_distribution: dict[str, set[str]] = {}
    for distribution, modules in (import_map or {}).items():
        modules_by_distribution[canonicalize_name(distribution)] = {
            str(module).split(".", 1)[0] for module in modules
        }
    reachable: set[str] = set()
    for component in scan.components:
        name = canonicalize_name(str(component.get("name", "")))
        declared_imports = {
            str(prop.get("value", "")).split(".", 1)[0]
            for prop in component.get("properties", ())
            if isinstance(prop, dict)
            and prop.get("name") == "pyflow:import-name"
            and prop.get("value")
        }
        candidates = modules_by_distribution.get(name) or declared_imports
        if not candidates:
            candidates = set(_COMMON_IMPORT_NAMES.get(name, ())) | {
                name.replace("-", "_"),
                name.replace("-", ""),
            }
        if candidates & imports:
            reachable.add(str(component.get("purl") or name))

    edges = {
        str(dependency.get("ref", "")): {
            str(target) for target in dependency.get("dependsOn", ()) or ()
        }
        for dependency in scan.dependencies
    }
    queue = list(reachable)
    while queue:
        current_ref = queue.pop()
        for target in edges.get(current_ref, ()):
            if target not in reachable:
                reachable.add(target)
                queue.append(target)
    return frozenset(reachable), tuple(findings)


def load_import_map(path: Path) -> dict[str, list[str]]:
    data = load_json_file(path)
    if not isinstance(data, dict) or not all(isinstance(value, list) for value in data.values()):
        raise ValueError("import map must be an object of distribution-to-module arrays")
    return {str(key): [str(item) for item in value] for key, value in data.items()}


def _python_files(roots: Iterable[str | Path]) -> Iterator[Path]:
    exclude = (*DEFAULT_IGNORED_DIRS, ".*")
    for value in roots:
        yield from discover_python_files(
            Path(value),
            recursive=True,
            exclude=exclude,
            skip_symlinks=True,
        )
