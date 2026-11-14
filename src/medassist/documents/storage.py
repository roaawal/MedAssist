"""Blob storage for patient uploads and preserved knowledge-source originals.

Local disk for development; Azure Blob Storage in Azure (connection string, or account URL + Entra ID).
Patient files and knowledge sources go to separate containers so their access rules can differ.
"""
from __future__ import annotations

import uuid
from functools import lru_cache
from pathlib import Path

from medassist.config import get_settings


def _blob_name(prefix: str, filename: str) -> str:
    # Random name + extension only: original filenames can contain patient names, and blob URLs end up in
    # logs and telemetry. The original filename is kept in the database (Document.filename).
    suffix = Path(filename).suffix.lower()[:10]
    return f"{prefix}/{uuid.uuid4().hex}{suffix}"


@lru_cache
def _service_client():
    from azure.storage.blob import BlobServiceClient

    s = get_settings()
    if s.azure_storage_connection_string:
        try:
            return BlobServiceClient.from_connection_string(s.azure_storage_connection_string)
        except ValueError:
            # Never echo the value: it holds the account key.
            raise RuntimeError(
                "AZURE_STORAGE_CONNECTION_STRING is not a full connection string. Copy it from the storage "
                "account > Access keys > Connection string (it contains AccountName= and AccountKey=), "
                "or set STORAGE_BACKEND=local."
            ) from None
    if s.azure_storage_account_url:
        from medassist.azure_auth import entra_credential

        return BlobServiceClient(account_url=s.azure_storage_account_url, credential=entra_credential())
    raise RuntimeError("STORAGE_BACKEND=azure_blob needs AZURE_STORAGE_CONNECTION_STRING or AZURE_STORAGE_ACCOUNT_URL")


def _container(name: str):
    container = _service_client().get_container_client(name)
    if not container.exists():
        container.create_container()  # private by default (no public access)
    return container


def save(prefix: str, filename: str, data: bytes, content_type: str, *, kb: bool = False) -> str:
    """Store bytes and return a storage URI. `prefix` is the patient code, or 'kb/<source code>'."""
    s = get_settings()
    name = _blob_name(prefix, filename)
    if s.storage_backend == "azure_blob":
        from azure.storage.blob import ContentSettings

        container_name = s.azure_blob_kb_container if kb else s.azure_blob_container
        _container(container_name).upload_blob(
            name, data, overwrite=False, content_settings=ContentSettings(content_type=content_type)
        )
        return f"azureblob://{container_name}/{name}"
    path = Path(s.local_upload_dir) / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return f"file://{path.as_posix()}"


def load(uri: str) -> bytes:
    if uri.startswith("azureblob://"):
        container, name = uri.removeprefix("azureblob://").split("/", 1)
        return _service_client().get_blob_client(container, name).download_blob().readall()
    if uri.startswith("file://"):
        return Path(uri.removeprefix("file://")).read_bytes()
    raise ValueError(f"Unsupported storage URI: {uri}")
