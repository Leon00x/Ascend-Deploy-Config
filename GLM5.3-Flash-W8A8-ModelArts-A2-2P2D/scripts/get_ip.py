import argparse
import ipaddress
import json
import os
from pathlib import Path
import socket
import sys
import time


IP_NAMES = ("P0_IP", "P1_IP", "D0_IP", "D1_IP")
NODE_NAMES = ("p0", "p1", "d0", "d1")


def ipv4(value):
    address = ipaddress.IPv4Address(value)
    if address.is_unspecified or address.is_loopback or address.is_multicast:
        raise ValueError(f"invalid pod IP: {address}")
    return str(address)


def route_interface(peer_ip):
    import psutil

    peer_ip = ipv4(peer_ip)
    # UDP connect selects the local address without sending a packet.
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.connect((peer_ip, 9))
        source_ip = sock.getsockname()[0]

    interfaces = [
        name for name, addresses in psutil.net_if_addrs().items()
        if any(addr.family == socket.AF_INET and addr.address == source_ip for addr in addresses)
    ]
    if len(interfaces) != 1:
        raise ValueError(f"route to {peer_ip} uses {source_ip}; expected one matching interface, found {interfaces}")
    return interfaces[0]


def load_rank_table(path, timeout):
    deadline = time.monotonic() + timeout
    detail = "rank table is incomplete"
    while time.monotonic() < deadline:
        try:
            table = json.loads(Path(path).read_text(encoding="utf-8-sig"))
            if isinstance(table, dict) and table.get("status") == "completed":
                return table
        except (OSError, ValueError) as error:
            detail = str(error)
        time.sleep(1)
    raise ValueError(f"waiting for {path} timed out: {detail}")


def table_addresses(table):
    groups = {}
    for group in table["server_group_list"]:
        group_id = int(group["group_id"])
        if group_id in groups:
            raise ValueError(f"duplicate rank table group_id {group_id}")
        groups[group_id] = group["server_list"]

    if set(groups) != {0, 1, 2} or [len(groups[i]) for i in range(3)] != [1, 1, 2]:
        raise ValueError("expected groups 0/1/2 with 1/1/2 pods (P0/P1/Decode)")
    decode = {}
    for pod in groups[2]:
        ranks = sorted(int(device["rank_id"]) for device in pod["device"])
        if ranks == list(range(8)):
            slot = 0
        elif ranks == list(range(8, 16)):
            slot = 1
        else:
            raise ValueError(f"unexpected Decode role NPU rank_id set: {ranks}")
        if slot in decode:
            raise ValueError(f"duplicate Decode pod with starting NPU rank_id {ranks[0]}")
        decode[slot] = pod["server_ip"]
    return groups[0][0]["server_ip"], groups[1][0]["server_ip"], decode[0], decode[1]


def resolve():
    pod_ip = ipv4(os.environ["POD_IP"])
    role = os.environ["NODE_ROLE"]
    if role not in ("p0", "p1", "decode"):
        raise ValueError("NODE_ROLE must be p0, p1, or decode")

    addresses = [os.getenv(name) for name in IP_NAMES]
    if any(addresses):
        if not all(addresses):
            raise ValueError("explicit configuration requires P0_IP, P1_IP, D0_IP and D1_IP")
    else:
        timeout = int(os.getenv("RANK_TABLE_TIMEOUT_S", "300"))
        if timeout <= 0:
            raise ValueError("RANK_TABLE_TIMEOUT_S must be positive")
        addresses = table_addresses(load_rank_table(os.environ["GLOBAL_RANK_TABLE_FILE_PATH"], timeout))

    addresses = tuple(map(ipv4, addresses))
    if len(set(addresses)) != 4 or pod_ip not in addresses:
        raise ValueError("expected four distinct pod IPs, including POD_IP")
    node = NODE_NAMES[addresses.index(pod_ip)]
    expected_role = "decode" if node.startswith("d") else node
    if expected_role != role:
        raise ValueError(f"NODE_ROLE={role} conflicts with POD_IP={pod_ip} mapped to {node}")
    return (node, pod_ip, *addresses)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--interface", metavar="PEER_IP",
                        help="print the interface for the route to PEER_IP")
    options = parser.parse_args()
    try:
        if options.interface is None:
            print(*resolve())
        else:
            print(route_interface(options.interface))
    except (ImportError, KeyError, OSError, TypeError, ValueError) as error:
        operation = "Network interface detection" if options.interface is not None else "Pod address resolution"
        print(f"[ERROR] {operation} failed: {error}", file=sys.stderr)
        sys.exit(1)
