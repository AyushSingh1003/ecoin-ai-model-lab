"""Unit tests for Google Drive inventory summarization and backoff logic (mocked)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

from ingestion.gdrive_sync import DriveNode, download_nodes, list_folder_children, summarize_inventory


def test_list_folder_children_passes_max_zero() -> None:
    fake_proc = MagicMock(returncode=0, stdout="[]", stderr="")
    with patch("ingestion.gdrive_sync.run_gdrive_cmd", return_value=fake_proc) as mock_cmd:
        res = list_folder_children("FOLDER_123")
        assert res == []
        mock_cmd.assert_called_once_with(["readonly", "ls", "FOLDER_123", "--max", "0", "--json"])


def test_summarize_inventory_pii_free() -> None:
    nodes = [
        DriveNode("f1", "Patient Folder", "application/vnd.google-apps.folder", 0, "", "MAY/Patient Folder", "root"),
        DriveNode("d1", "bill.pdf", "application/pdf", 12345, "", "MAY/Patient Folder/bill.pdf", "f1"),
        DriveNode("d2", "empty.pdf", "application/pdf", 0, "", "MAY/Patient Folder/empty.pdf", "f1"),
        DriveNode("d3", "tariff.xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", 5000, "", "TARIFF/tariff.xlsx", "root"),
    ]
    summary = summarize_inventory(nodes)
    assert summary["total_folders"] == 1
    assert summary["total_files"] == 3
    assert summary["zero_byte_files"] == 1
    assert summary["extensions"][".pdf"] == 2
    assert summary["extensions"][".xlsx"] == 1


def test_download_nodes_skips_existing(tmp_path: Path) -> None:
    existing = tmp_path / "TARIFF" / "tariff.xlsx"
    existing.parent.mkdir(parents=True)
    existing.write_bytes(b"12345")

    nodes = [
        DriveNode("d3", "tariff.xlsx", "application/octet-stream", 5, "", "TARIFF/tariff.xlsx", "root"),
    ]
    with patch("ingestion.gdrive_sync.run_gdrive_cmd") as mock_cmd:
        stats = download_nodes(nodes, dest_dir=tmp_path, throttle_sec=0)
        assert stats["skipped_existing"] == 1
        assert stats["downloaded"] == 0
        mock_cmd.assert_not_called()
