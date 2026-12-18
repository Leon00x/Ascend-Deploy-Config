import argparse
import ipaddress
import json
import os
import socket
import sys
import time


def ipv4(value):
    address = ipaddress.IPv4Address(value)
    if address.is_unspecified or address.is_multicast or address.is_loopback:
        raise ValueError(f"invalid node address: {address}")
    return str(address)


def wait_for_rank_table(path, timeout):
    deadline = time.monotonic() + timeout
    last_error = 'rank table status is not completed'
    while time.monotonic() < deadline:
        try:
            with open(path, encoding='utf-8-sig') as rank_file:
                table = json.load(rank_file)
            if not isinstance(table, dict):
                raise ValueError('rank table must be a JSON object')
            if table.get('status') == 'completed':
                return table
        except (OSError, ValueError) as error:
            last_error = str(error)
        time.sleep(min(1, max(0, deadline - time.monotonic())))
    raise ValueError(f'timed out reading {path}: {last_error}')


def resolve_ips(role):
    addresses = {'prefill': os.getenv('PREFILL_IP'), 'decode': os.getenv('DECODE_IP')}
    addresses = {key: ipv4(value) if value else None for key, value in addresses.items()}
    pod_ip = os.getenv('POD_IP')
    if pod_ip:
        pod_ip = ipv4(pod_ip)
        if addresses[role] and addresses[role] != pod_ip:
            raise ValueError(f'POD_IP conflicts with the configured {role} IP')

    if not all(addresses.values()):
        path = os.getenv('GLOBAL_RANK_TABLE_FILE_PATH')
        if not path:
            raise ValueError('set GLOBAL_RANK_TABLE_FILE_PATH or provide both PREFILL_IP and DECODE_IP')
        timeout = int(os.getenv('RANK_TABLE_TIMEOUT_S', '120'))
        if timeout <= 0:
            raise ValueError('RANK_TABLE_TIMEOUT_S must be positive')
        table = wait_for_rank_table(path, timeout)
        nodes = {
            ipv4(server['server_ip'])
            for group in table['server_group_list']
            for server in group['server_list']
        }
        if len(nodes) != 2:
            raise ValueError(f'1P1D requires two distinct rank table node IPs, found {len(nodes)}')
        peer = 'decode' if role == 'prefill' else 'prefill'
        local_ip = pod_ip or addresses[role]
        if not local_ip and addresses[peer]:
            candidates = nodes - {addresses[peer]}
        elif not local_ip:
            candidates = nodes.intersection(socket.gethostbyname_ex(socket.gethostname())[2])
        else:
            candidates = nodes.intersection({local_ip})
        if len(candidates) != 1:
            raise ValueError('unable to identify the local rank table node; set POD_IP')
        addresses[role] = candidates.pop()
        peer_ip = (nodes - {addresses[role]}).pop()
        if addresses[peer] and addresses[peer] != peer_ip:
            raise ValueError(f'configured {peer} IP does not match the rank table')
        addresses[peer] = peer_ip

    if addresses['prefill'] == addresses['decode']:
        raise ValueError('prefill and decode must have distinct node IPs')
    return addresses['prefill'], addresses['decode']


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('role', choices=('prefill', 'decode'))
    args = parser.parse_args()
    try:
        print(*resolve_ips(args.role))
    except (KeyError, OSError, TypeError, ValueError) as error:
        print(f'[ERROR] {error}', file=sys.stderr)
        sys.exit(1)
