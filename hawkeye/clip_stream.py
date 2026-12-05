"""
Motion-clip upload over TCP (Pi → laptop).

Pi dials the laptop's ClipInboxServer after encoding left/right mp4 + meta.
Laptop writes the same event_* layout used by event_package.poll_next so YOLO
path stays unchanged. Share publish remains the fallback when upload fails.

HKCL:
  magic[4]=HKCL  ver=u8  reserved=u8
  meta_len=u32  left_len=u32  right_len=u32
  meta_json[meta_len]  left.mp4[left_len]  right.mp4[right_len]
"""

from __future__ import annotations

import json
import socket
import struct
import threading
import time
from pathlib import Path
from typing import Any

from hawkeye import event_package as pkg

MAGIC = b"HKCL"
VERSION = 1
HEADER = struct.Struct("!4sBBIII")  # magic, ver, reserved, meta, left, right
DEFAULT_CLIP_PORT = 8767
MAX_PART = 250_000_000  # 250 MB per side — safety cap


def _recv_exact(sock: socket.socket, n: int) -> bytes | None:
    chunks: list[bytes] = []
    got = 0
    while got < n:
        try:
            part = sock.recv(min(65536, n - got))
        except OSError:
            return None
        if not part:
            return None
        chunks.append(part)
        got += len(part)
    return b"".join(chunks)


def upload_package(
    host: str,
    port: int,
    tmp_dir: Path,
    *,
    timeout_s: float = 60.0,
) -> bool:
    """
    Upload a prepared .tmp_event_* dir (left.mp4, right.mp4, meta.json) to laptop.
    Returns True on success.
    """
    host = (host or "").strip()
    if not host or port <= 0:
        return False
    tmp_dir = Path(tmp_dir)
    left = tmp_dir / pkg.LEFT_NAME
    right = tmp_dir / pkg.RIGHT_NAME
    meta_path = tmp_dir / pkg.META_NAME
    if not left.is_file() or not right.is_file():
        return False
    try:
        meta_b = meta_path.read_bytes() if meta_path.is_file() else b"{}"
        left_b = left.read_bytes()
        right_b = right.read_bytes()
    except OSError:
        return False
    if len(left_b) > MAX_PART or len(right_b) > MAX_PART:
        return False

    hdr = HEADER.pack(MAGIC, VERSION, 0, len(meta_b), len(left_b), len(right_b))
    sock = None
    try:
        sock = socket.create_connection((host, int(port)), timeout=min(8.0, timeout_s))
        sock.settimeout(timeout_s)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        sock.sendall(hdr)
        sock.sendall(meta_b)
        sock.sendall(left_b)
        sock.sendall(right_b)
        # Bytes are on the wire — treat as success even if ack is slow/missing
        # so we don't also publish to the share (duplicate Call).
        try:
            sock.settimeout(5.0)
            ack = _recv_exact(sock, 2)
            if ack is not None and ack != b"OK":
                print(f"  · TCP clip ack unexpected from {host}:{port}: {ack!r}")
        except OSError:
            pass
        return True
    except OSError as exc:
        print(f"  · TCP clip upload failed → {host}:{port}: {exc}")
        return False
    finally:
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass


class ClipInboxServer:
    """Laptop-side: accept HKCL uploads into events_dir as READY event packages."""

    def __init__(self, events_dir: Path, port: int = DEFAULT_CLIP_PORT, host: str = "0.0.0.0"):
        self.events_dir = Path(events_dir)
        self.port = int(port)
        self.host = host
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.received = 0

    def start(self) -> None:
        if self._thread is not None:
            return
        try:
            pkg.ensure_events_dir(self.events_dir)
        except OSError as exc:
            print(f"  ✗ Clip inbox events dir failed: {exc}")
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._serve, daemon=True, name="hk-clip-inbox")
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        try:
            s = socket.create_connection(("127.0.0.1", self.port), timeout=0.2)
            s.close()
        except OSError:
            pass

    def _serve(self) -> None:
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            srv.bind((self.host, self.port))
            srv.listen(4)
            srv.settimeout(1.0)
        except OSError as exc:
            print(f"  ✗ Clip inbox bind failed on :{self.port}: {exc}")
            return
        print(f"  ✓ Clip inbox TCP on 0.0.0.0:{self.port}  → {self.events_dir}")
        while not self._stop.is_set():
            try:
                conn, addr = srv.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            threading.Thread(
                target=self._client, args=(conn, addr),
                daemon=True, name="hk-clip-rx",
            ).start()
        try:
            srv.close()
        except OSError:
            pass

    def _client(self, conn: socket.socket, addr) -> None:
        tmp: Path | None = None
        try:
            conn.settimeout(120.0)
            hdr = _recv_exact(conn, HEADER.size)
            if hdr is None:
                return
            magic, ver, _res, meta_len, left_len, right_len = HEADER.unpack(hdr)
            if magic != MAGIC or ver != VERSION:
                return
            if (
                meta_len > 2_000_000
                or left_len > MAX_PART
                or right_len > MAX_PART
                or left_len < 1
                or right_len < 1
            ):
                return
            meta_b = _recv_exact(conn, meta_len) if meta_len else b"{}"
            left_b = _recv_exact(conn, left_len)
            right_b = _recv_exact(conn, right_len)
            if meta_b is None or left_b is None or right_b is None:
                return

            tmp = pkg.begin_package(self.events_dir)
            (tmp / pkg.LEFT_NAME).write_bytes(left_b)
            (tmp / pkg.RIGHT_NAME).write_bytes(right_b)
            try:
                meta: dict[str, Any] = json.loads(meta_b.decode("utf-8"))
                if not isinstance(meta, dict):
                    meta = {}
            except (UnicodeDecodeError, json.JSONDecodeError):
                meta = {}
            meta["received_via"] = "HKCL"
            meta["from"] = f"{addr[0]}:{addr[1]}"
            meta.setdefault("source", "tcp_clip")
            (tmp / pkg.META_NAME).write_text(
                json.dumps(meta, indent=2), encoding="utf-8",
            )
            final = pkg.publish_package(tmp, self.events_dir)
            tmp = None
            self.received += 1
            try:
                conn.sendall(b"OK")
            except OSError:
                pass
            print(f"  ✓ TCP clip received  {final.name}  (from {addr[0]})")
        except OSError as exc:
            print(f"  · Clip inbox error from {addr}: {exc}")
        finally:
            if tmp is not None:
                try:
                    import shutil
                    shutil.rmtree(tmp, ignore_errors=True)
                except Exception:  # noqa: BLE001
                    pass
            try:
                conn.close()
            except OSError:
                pass
