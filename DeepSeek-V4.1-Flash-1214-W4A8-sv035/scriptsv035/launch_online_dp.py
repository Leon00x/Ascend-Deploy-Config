import argparse
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--template', type=Path, required=True)
    parser.add_argument('--dp-size', type=int, required=True)
    parser.add_argument('--tp-size', type=int, default=1)
    parser.add_argument('--pcp-size', type=int, default=1)
    parser.add_argument('--pp-size', type=int, default=1)
    parser.add_argument('--dp-size-local', type=int)
    parser.add_argument('--dp-rank-start', type=int, default=0)
    parser.add_argument('--dp-address', required=True)
    parser.add_argument('--dp-rpc-port', type=int, default=12321)
    parser.add_argument('--vllm-start-port', type=int, default=7100)
    # Keep vLLM options out of the launcher's own argparse namespace.
    parser.add_argument('vllm_args', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.vllm_args:
        if args.vllm_args[0] != '--':
            parser.error('expected -- before vLLM arguments')
        args.vllm_args = args.vllm_args[1:]
    args.template = args.template.resolve()
    if not args.template.is_file():
        parser.error(f'template not found: {args.template}')
    if args.dp_size_local is None:
        args.dp_size_local = args.dp_size
    if (min(args.dp_size, args.tp_size, args.pcp_size, args.pp_size, args.dp_size_local) <= 0 or args.dp_rank_start < 0
            or args.dp_rank_start + args.dp_size_local > args.dp_size):
        parser.error('invalid DP rank range or parallel size')
    if (not 1 <= args.dp_rpc_port <= 65535
            or args.vllm_start_port < 1 or args.vllm_start_port + args.dp_size_local - 1 > 65535):
        parser.error('invalid engine port range')
    return args


def active_groups(processes):
    active = []
    for process in processes:
        process.poll()
        try:
            os.killpg(process.pid, 0)
        except ProcessLookupError:
            continue
        except PermissionError:
            # A group may still exist while its leader exits. Poll again on the next pass.
            pass
        active.append(process)
    return active


def signal_groups(processes, sig):
    for process in processes:
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            pass
        except PermissionError as error:
            # Keep cleaning up the other ranks and preserve the original exit status.
            print(f'[WARN] Cannot send {sig.name} to group {process.pid}: {error}', file=sys.stderr)


def stop_workers(processes):
    signal_groups(active_groups(processes), signal.SIGTERM)
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline and active_groups(processes):
        time.sleep(0.1)
    signal_groups(active_groups(processes), signal.SIGKILL)
    for process in processes:
        try:
            process.wait(timeout=max(0.1, deadline + 1 - time.monotonic()))
        except subprocess.TimeoutExpired:
            print(f'[ERROR] Timed out reaping worker PID {process.pid}', file=sys.stderr)


def launch(args):
    processes = []
    stop_signal = None
    devices_per_rank = args.tp_size * args.pcp_size * args.pp_size

    def request_stop(signum, _frame):
        nonlocal stop_signal
        stop_signal = signum

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)

    try:
        for index in range(args.dp_size_local):
            if stop_signal is not None:
                break
            rank = args.dp_rank_start + index
            port = args.vllm_start_port + index
            first_device = index * devices_per_rank
            devices = ','.join(str(device) for device in range(first_device, first_device + devices_per_rank))
            command = ['bash', str(args.template), devices, str(port), str(args.dp_size),
                       str(rank), args.dp_address, str(args.dp_rpc_port), str(args.tp_size), str(args.pcp_size), str(args.pp_size),
                       *args.vllm_args]
            print(f'[INFO] Launching DP rank={rank} port={port} devices={devices}', flush=True)
            processes.append(subprocess.Popen(command, start_new_session=True))

        while stop_signal is None:
            for offset, process in enumerate(processes):
                status = process.poll()
                if status is not None:
                    rank = args.dp_rank_start + offset
                    print(f'[ERROR] DP rank {rank} exited (status {status})', file=sys.stderr)
                    return 128 - status if status < 0 else status or 1
            time.sleep(0.2)
        return 128 + stop_signal
    except OSError as error:
        print(f'[ERROR] {error}', file=sys.stderr)
        return 1
    finally:
        stop_workers(processes)


if __name__ == '__main__':
    sys.exit(launch(parse_args()))
