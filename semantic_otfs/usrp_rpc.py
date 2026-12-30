"""Small length-prefixed RPC framing shared by the USRP host and server."""

from __future__ import annotations

import json
import socket
import struct


_PREFIX = struct.Struct("!IQ")
MAX_HEADER_BYTES = 1 << 20
MAX_PAYLOAD_BYTES = 1 << 30


def recv_exact(sock: socket.socket, size: int) -> bytes:
    output = bytearray()
    while len(output) < size:
        chunk = sock.recv(size - len(output))
        if not chunk:
            raise EOFError("socket closed while receiving a USRP RPC packet")
        output.extend(chunk)
    return bytes(output)


def send_packet(sock: socket.socket, header: dict, payload: bytes = b"") -> None:
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    if len(header_bytes) > MAX_HEADER_BYTES:
        raise ValueError("USRP RPC header is too large")
    if len(payload) > MAX_PAYLOAD_BYTES:
        raise ValueError("USRP RPC payload is too large")
    sock.sendall(_PREFIX.pack(len(header_bytes), len(payload)))
    sock.sendall(header_bytes)
    if payload:
        sock.sendall(payload)


def recv_packet(sock: socket.socket) -> tuple[dict, bytes]:
    raw = recv_exact(sock, _PREFIX.size)
    header_size, payload_size = _PREFIX.unpack(raw)
    if header_size > MAX_HEADER_BYTES or payload_size > MAX_PAYLOAD_BYTES:
        raise ValueError("USRP RPC packet exceeds the configured size limit")
    header = json.loads(recv_exact(sock, header_size).decode("utf-8"))
    if not isinstance(header, dict):
        raise ValueError("USRP RPC header must be a JSON object")
    return header, recv_exact(sock, payload_size) if payload_size else b""
