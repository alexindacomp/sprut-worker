"""Canonical text of IP addresses and prefixes (sprut-contracts tools/validate.py ``ip_text``).

Shared by the agent and the trainer (no protobuf or gRPC import). Rules:
docs/collectives.md 3.2 rule 11 ``address_format`` (0.10.1, #23 QA-1).
"""

from __future__ import annotations

import ipaddress
from typing import Final

IpAddress = ipaddress.IPv4Address | ipaddress.IPv6Address
IpNetwork = ipaddress.IPv4Network | ipaddress.IPv6Network

_IPV4_MAPPED: Final = ipaddress.IPv6Network("::ffff:0:0/96")


def ip_text(address: IpAddress) -> str:
    """The canonical text of ``address`` (reference ``ip_text``), independent of ``str()``.

    IPv4: dotted decimal. IPv6: RFC 5952 section 4: lowercase hex without
    leading zeros, the longest run of two or more zero groups (the first one
    on a tie) written as ``::``. ``str()`` of an IPv4-mapped address changed
    in Python 3.13 (sprut-contracts 0.10.1, #23 QA-1).
    """
    if address.version == 4:
        return ".".join(str(b) for b in address.packed)
    groups = [int.from_bytes(address.packed[i : i + 2], "big") for i in range(0, 16, 2)]
    best_length, best_start = 0, -1
    start: int | None = None
    for index, group in enumerate([*groups, 1]):
        if group == 0 and start is None:
            start = index
        elif group != 0 and start is not None:
            if index - start > best_length:
                best_length, best_start = index - start, start
            start = None
    hexes = [f"{g:x}" for g in groups]
    if best_length < 2:
        return ":".join(hexes)
    head = ":".join(hexes[:best_start])
    return head + "::" + ":".join(hexes[best_start + best_length :])


def prefix_text(network: IpNetwork) -> str:
    """The canonical text of a prefix: its network address by ip_text, then the length."""
    return f"{ip_text(network.network_address)}/{network.prefixlen}"


def unmapped(address: IpAddress) -> IpAddress:
    """The IPv4 form of an IPv4-mapped IPv6 address (``::ffff:a.b.c.d``), else ``address``.

    Dual-stack sockets, getsockname and getpeername can return the mapped
    form; the agent never advertises or compares it (it aliases an IPv4 host).
    """
    if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped is not None:
        return address.ipv4_mapped
    return address


def canonical_ip(text: str) -> IpAddress | None:
    """The address when ``text`` is its canonical form (IPv4 dotted, IPv6 RFC 5952), else None.

    An IPv4-mapped IPv6 address is never canonical, in any notation (rule 11
    ``address_format``, sprut-contracts 0.10.1).
    """
    if "%" in text:
        return None
    try:
        address = ipaddress.ip_address(text)
    except ValueError:
        return None
    if address.version == 6 and address in _IPV4_MAPPED:
        return None
    return address if ip_text(address) == text else None


def canonical_prefix(text: str) -> IpNetwork | None:
    """The network when ``text`` is a canonical CIDR prefix (no host bits, no zone), else None.

    A prefix whose network address is IPv4-mapped is never canonical (0.10.1).
    """
    if "%" in text or "/" not in text:
        return None
    try:
        network = ipaddress.ip_network(text, strict=True)
    except ValueError:
        return None
    if network.version == 6 and network.network_address in _IPV4_MAPPED:
        return None
    return network if prefix_text(network) == text else None
