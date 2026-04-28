from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import socket
from typing import Iterable

from scapy.all import IP, IPv6, PcapReader, Raw, TCP, UDP
from scapy.utils import PcapNgWriter, PcapWriter

from rdpg.morphing import PacketContext, ReversibleMorpher


SUPPORTED_SUFFIXES = {".pcap", ".pcapng"}


@dataclass
class CaptureStats:
    total_packets: int = 0
    transport_packets: int = 0
    raw_payload_packets: int = 0
    modified_packets: int = 0
    payload_bytes: int = 0

    def to_dict(self) -> dict[str, int]:
        return {
            "total_packets": self.total_packets,
            "transport_packets": self.transport_packets,
            "raw_payload_packets": self.raw_payload_packets,
            "modified_packets": self.modified_packets,
            "payload_bytes": self.payload_bytes,
        }


class FlowTracker:
    def __init__(self) -> None:
        self._counters: dict[bytes, int] = {}

    def next_context(self, packet) -> PacketContext | None:
        flow_key = packet_flow_key(packet)
        if flow_key is None:
            return None
        ordinal = self._counters.get(flow_key, 0)
        self._counters[flow_key] = ordinal + 1
        flow_id = hashlib.sha256(flow_key).digest()
        return PacketContext(flow_id=flow_id, ordinal=ordinal)


def packet_flow_key(packet) -> bytes | None:
    if IP in packet:
        layer = packet[IP]
        family = socket.AF_INET
        src = socket.inet_pton(family, layer.src)
        dst = socket.inet_pton(family, layer.dst)
    elif IPv6 in packet:
        layer = packet[IPv6]
        family = socket.AF_INET6
        src = socket.inet_pton(family, layer.src)
        dst = socket.inet_pton(family, layer.dst)
    else:
        return None

    if TCP in packet:
        transport = packet[TCP]
        proto = b"\x06"
    elif UDP in packet:
        transport = packet[UDP]
        proto = b"\x11"
    else:
        return None

    sport = int(transport.sport).to_bytes(2, "big", signed=False)
    dport = int(transport.dport).to_bytes(2, "big", signed=False)
    return proto + src + dst + sport + dport


def iter_capture_paths(path: Path) -> Iterable[Path]:
    if path.is_file():
        if path.suffix.lower() in SUPPORTED_SUFFIXES:
            yield path
        return

    for candidate in sorted(path.rglob("*")):
        if candidate.is_file() and candidate.suffix.lower() in SUPPORTED_SUFFIXES:
            yield candidate


def inspect_pcap(path: Path) -> CaptureStats:
    stats = CaptureStats()
    with PcapReader(str(path)) as reader:
        for packet in reader:
            stats.total_packets += 1
            if TCP in packet or UDP in packet:
                stats.transport_packets += 1
            payload = get_transport_payload(packet)
            if payload is None:
                continue
            stats.raw_payload_packets += 1
            stats.payload_bytes += len(payload)
    return stats


def get_transport_payload(packet) -> bytes | None:
    if Raw not in packet:
        return None
    if TCP not in packet and UDP not in packet:
        return None
    return bytes(packet[Raw].load)


def set_transport_payload(packet, payload: bytes) -> None:
    packet[Raw].load = payload

    if IP in packet:
        del packet[IP].len
        del packet[IP].chksum
    if IPv6 in packet:
        del packet[IPv6].plen
    if TCP in packet:
        del packet[TCP].chksum
    if UDP in packet:
        del packet[UDP].len
        del packet[UDP].chksum


def make_writer(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() == ".pcapng":
        return PcapNgWriter(str(path))
    return PcapWriter(str(path), sync=True)


def morph_capture(
    input_path: Path,
    output_path: Path,
    morpher: ReversibleMorpher,
    reverse: bool = False,
) -> CaptureStats:
    stats = CaptureStats()
    tracker = FlowTracker()

    with PcapReader(str(input_path)) as reader:
        writer = make_writer(output_path)
        try:
            for packet in reader:
                stats.total_packets += 1
                if TCP in packet or UDP in packet:
                    stats.transport_packets += 1

                payload = get_transport_payload(packet)
                if payload is None:
                    writer.write(packet)
                    continue

                stats.raw_payload_packets += 1
                stats.payload_bytes += len(payload)

                ctx = tracker.next_context(packet)
                if ctx is None:
                    writer.write(packet)
                    continue

                new_payload = morpher.inverse(payload, ctx) if reverse else morpher.transform(payload, ctx)
                if new_payload != payload:
                    set_transport_payload(packet, new_payload)
                    stats.modified_packets += 1
                writer.write(packet)
        finally:
            writer.close()

    return stats


def export_payloads_to_jsonl(
    inputs: list[Path],
    output_path: Path,
    limit_per_file: int | None = None,
) -> int:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0

    with output_path.open("w", encoding="utf-8") as handle:
        for input_path in inputs:
            tracker = FlowTracker()
            emitted = 0
            with PcapReader(str(input_path)) as reader:
                for packet_index, packet in enumerate(reader):
                    payload = get_transport_payload(packet)
                    if payload is None:
                        continue

                    ctx = tracker.next_context(packet)
                    if ctx is None:
                        continue

                    record = {
                        "capture": str(input_path),
                        "label": input_path.stem,
                        "packet_index": packet_index,
                        "flow_ordinal": ctx.ordinal,
                        "payload_len": len(payload),
                        "payload_hex": payload.hex(),
                    }
                    handle.write(json.dumps(record, ensure_ascii=True) + "\n")
                    written += 1
                    emitted += 1

                    if limit_per_file is not None and emitted >= limit_per_file:
                        break

    return written
