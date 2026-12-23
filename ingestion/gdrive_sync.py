"""Rate-limit-safe Google Drive inventory and sync client using the `gdrive` CLI.

Respects Drive API quotas via exponential backoff + persistent resume manifest.
Stores downloaded files strictly under git-ignored `data/raw/` and masks PII in logs.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from utils.privacy import mask_identifier

FOLDER_MIME = "application/vnd.google-apps.folder"
DEFAULT_ROOT_FOLDER_ID = "1Gfkbl60ry8HFwlmabPmoyMwYQPGSajAm"
TARIFF_FOLDER_ID = "1GYsxvZDpFxjV2hpXCVfabRpXKuhSko4S"


@dataclass
class DriveNode:
    """Metadata for a Google Drive file or folder."""

    file_id: str
    name: str
    mime_type: str
    size_bytes: int
    modified_time: str
    relative_path: str
    parent_id: str


def run_gdrive_cmd(
    args: List[str],
    max_retries: int = 6,
    base_delay_sec: float = 3.0,
) -> subprocess.CompletedProcess[str]:
    """Run a `gdrive readonly` command with exponential backoff on rate limits."""
    cmd = ["gdrive", *args]
    use_shell = os.name == "nt"
    cmd_arg: Any = subprocess.list2cmdline(cmd) if use_shell else cmd
    for attempt in range(max_retries):
        proc = subprocess.run(cmd_arg, shell=use_shell, capture_output=True, text=True, check=False)
        if proc.returncode == 0:
            return proc
        combined = f"{proc.stdout}\n{proc.stderr}"
        is_rate_limit = "RATE_LIMIT_EXCEEDED" in combined or "Quota exceeded" in combined or "403" in combined
        if not is_rate_limit or attempt == max_retries - 1:
            return proc
        sleep_s = base_delay_sec * (2**attempt) + random.uniform(0.2, 1.5)
        time.sleep(sleep_s)
    return proc  # pragma: no cover


def list_folder_children(folder_id: str, max_items: int = 0) -> List[Dict[str, Any]]:
    """List direct children of a Google Drive folder using `gdrive readonly ls --json`."""
    args = ["readonly", "ls", folder_id, "--max", str(max_items), "--json"]
    proc = run_gdrive_cmd(args)
    if proc.returncode != 0:
        raise RuntimeError(f"gdrive ls failed for {folder_id}: {proc.stderr or proc.stdout}")
    raw = proc.stdout.strip()
    if not raw:
        return []
    return json.loads(raw)


def crawl_drive_inventory(
    root_folder_id: str,
    manifest_path: Path,
    throttle_sec: float = 0.35,
    max_folders: Optional[int] = None,
) -> List[DriveNode]:
    """Recursively crawl a Drive folder tree with checkpointing and PII-masked logging."""
    nodes: List[DriveNode] = []
    queue: List[tuple[str, str]] = [(root_folder_id, "")]
    visited_folders = 0

    while queue:
        if max_folders is not None and visited_folders >= max_folders:
            break
        folder_id, rel_prefix = queue.pop(0)
        visited_folders += 1

        children = list_folder_children(folder_id)
        for item in children:
            item_id = str(item["id"])
            name = str(item.get("name") or item_id)
            mime = str(item.get("mimeType") or "")
            size = int(item.get("size") or 0)
            mod_time = str(item.get("modifiedTime") or "")
            rel_path = f"{rel_prefix}/{name}" if rel_prefix else name

            node = DriveNode(
                file_id=item_id,
                name=name,
                mime_type=mime,
                size_bytes=size,
                modified_time=mod_time,
                relative_path=rel_path,
                parent_id=folder_id,
            )
            nodes.append(node)
            if mime == FOLDER_MIME:
                queue.append((item_id, rel_path))

        if visited_folders % 10 == 0:
            manifest_path.parent.mkdir(parents=True, exist_ok=True)
            manifest_path.write_text(
                json.dumps([asdict(n) for n in nodes], indent=2),
                encoding="utf-8",
            )
            print(
                f"Crawled {visited_folders} folders, discovered {len(nodes)} nodes "
                f"(last folder token={mask_identifier(folder_id, 'DRV')})"
            )
        time.sleep(throttle_sec)

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps([asdict(n) for n in nodes], indent=2),
        encoding="utf-8",
    )
    return nodes


def download_nodes(
    nodes: List[DriveNode],
    dest_dir: Path,
    extensions: Optional[set[str]] = None,
    throttle_sec: float = 0.25,
    max_files: Optional[int] = None,
) -> Dict[str, int]:
    """Download non-folder Drive nodes to `dest_dir`, skipping already-downloaded matching sizes."""
    stats = {"downloaded": 0, "skipped_existing": 0, "failed": 0, "zero_byte_remote": 0}
    processed = 0

    for node in nodes:
        if node.mime_type == FOLDER_MIME:
            continue
        ext = Path(node.name).suffix.lower()
        if extensions and ext not in extensions:
            continue
        if max_files is not None and processed >= max_files:
            break

        processed += 1
        target = dest_dir / node.relative_path
        target.parent.mkdir(parents=True, exist_ok=True)

        if node.size_bytes == 0:
            stats["zero_byte_remote"] += 1

        if target.exists() and target.stat().st_size == node.size_bytes and node.size_bytes > 0:
            stats["skipped_existing"] += 1
            continue

        proc = run_gdrive_cmd(["readonly", "download", node.file_id, "--out", str(target)])
        if proc.returncode == 0 and target.exists():
            stats["downloaded"] += 1
        else:
            stats["failed"] += 1
        time.sleep(throttle_sec)

    return stats


def summarize_inventory(nodes: List[DriveNode]) -> Dict[str, Any]:
    """Produce a PII-free aggregate summary of a Drive inventory."""
    folders = [n for n in nodes if n.mime_type == FOLDER_MIME]
    files = [n for n in nodes if n.mime_type != FOLDER_MIME]
    ext_counts: Dict[str, int] = {}
    zero_byte_files = 0
    for f in files:
        ext = Path(f.name).suffix.lower() or "<no_ext>"
        ext_counts[ext] = ext_counts.get(ext, 0) + 1
        if f.size_bytes == 0:
            zero_byte_files += 1
    return {
        "total_nodes": len(nodes),
        "total_folders": len(folders),
        "total_files": len(files),
        "zero_byte_files": zero_byte_files,
        "extensions": ext_counts,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Inventory or download ECOIN Drive dataset safely.")
    parser.add_argument("--folder-id", default=DEFAULT_ROOT_FOLDER_ID, help="Google Drive folder ID.")
    parser.add_argument("--manifest", type=Path, default=Path("data/raw/drive_manifest.json"))
    parser.add_argument("--dest-dir", type=Path, default=Path("data/raw/drive_sync"))
    parser.add_argument("--download", action="store_true", help="Download files listed in crawl.")
    parser.add_argument("--ext", nargs="*", default=None, help="Optional extensions filter, e.g. .pdf .xlsx")
    parser.add_argument("--max-folders", type=int, default=None)
    parser.add_argument("--max-files", type=int, default=None)
    args = parser.parse_args()

    nodes = crawl_drive_inventory(
        root_folder_id=args.folder_id,
        manifest_path=args.manifest,
        max_folders=args.max_folders,
    )
    summary = summarize_inventory(nodes)
    print("Drive Inventory Summary (PII-free):", json.dumps(summary, indent=2))

    if args.download:
        ext_set = {e.lower() if e.startswith(".") else f".{e.lower()}" for e in args.ext} if args.ext else None
        dl_stats = download_nodes(
            nodes,
            dest_dir=args.dest_dir,
            extensions=ext_set,
            max_files=args.max_files,
        )
        print("Download Stats:", json.dumps(dl_stats, indent=2))


if __name__ == "__main__":
    main()
