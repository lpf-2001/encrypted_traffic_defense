from __future__ import annotations

from pathlib import Path
from typing import Iterator

from scapy.all import PcapNgReader, PcapReader
from scapy.layers.inet import IP, TCP
from scapy.layers.inet6 import IPv6


def open_packet_reader(path: Path):
    if path.suffix.lower() == ".pcapng":
        return PcapNgReader(str(path))
    return PcapReader(str(path))


def iter_tcp_payloads(path: Path) -> Iterator[bytes]:
    reader = open_packet_reader(path)
    try:
        for pkt in reader:
            if TCP not in pkt:
                continue
            if IP not in pkt and IPv6 not in pkt:
                continue
            payload = bytes(pkt[TCP].payload)
            if not payload:
                continue
            yield payload
    finally:
        reader.close()


def iter_ip_tcp_packets(path: Path) -> Iterator[tuple[bytes, bytes]]:
    """Yield packet bytes starting from IP/IPv6 plus the TCP payload bytes."""
    reader = open_packet_reader(path)
    try:
        for pkt in reader:
            if TCP not in pkt:
                continue
            if IP in pkt:
                network_layer = pkt[IP]
            elif IPv6 in pkt:
                network_layer = pkt[IPv6]
            else:
                continue

            payload = bytes(pkt[TCP].payload)
            if not payload:
                continue
            yield bytes(network_layer), payload
    finally:
        reader.close()
