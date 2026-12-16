"""Apply tuning overrides to each rank's template before starting vLLM."""

import argparse
import json
import os
import re
import sys


def positive_int(value):
    if not value.isascii() or not value.isdigit() or int(value) < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return int(value)


def size(value):
    # vLLM distinguishes decimal (k/m/g) and binary (K/M/G) units.
    if not re.fullmatch(r"[1-9][0-9]*[kKmMgGtT]?", value):
        raise argparse.ArgumentTypeError("expected a positive size, e.g. 1048576 or 1M")
    return value


def utilization(value):
    if not 0 < float(value) <= 1:
        raise argparse.ArgumentTypeError("expected a fraction in (0, 1]")
    return float(value)


def json_object(value):
    try:
        obj = json.loads(value)
        json.dumps(obj, allow_nan=False)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid JSON: {exc}") from exc
    if not isinstance(obj, dict):
        raise argparse.ArgumentTypeError("expected a JSON object")
    return value  # Pass the complete JSON argument to vLLM as supplied.


SWITCHES = {
    "enable-prefix-caching": "disable-prefix-caching",
    "enable-log-requests": "disable-log-requests",
    "enable-prompt-tokens-details": "disable-prompt-tokens-details",
    "enable-chunked-prefill": "disable-chunked-prefill",
    "async-scheduling": "no-async-scheduling",
    "enforce-eager": "no-enforce-eager",
    "swa-bounded-replay": "no-swa-bounded-replay",
}


def parse_overrides(argv, pooled_decode=False):
    parser = argparse.ArgumentParser(
        prog="entrypoint.sh [prefill|decode]", allow_abbrev=False,
        argument_default=argparse.SUPPRESS,
        description="Override vLLM tuning defaults. Configure topology and ports in ModelArts environment variables.",
    )
    for name in ("max-num-batched-tokens", "max-num-seqs", "block-size"):
        parser.add_argument("--" + name, type=positive_int)
    parser.add_argument("--max-model-len", type=size)
    parser.add_argument("--kv-cache-memory-bytes", type=size)
    parser.add_argument("--gpu-memory-utilization", type=utilization)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--served-model-name")
    for name in ("speculative-config", "additional-config", "compilation-config", "engram-config"):
        parser.add_argument("--" + name, type=json_object, metavar="JSON",
                            help="Replace the entire JSON object for this option.")
    for name, inverse in SWITCHES.items():
        parser.add_argument("--" + name, action="store_true")
        negatives = ["--" + inverse]
        if name.startswith("enable-"):
            negatives.append("--no-" + name)  # Older vLLM spelling used in the Decode template.
        parser.add_argument(*negatives, dest=name.replace("-", "_"), action="store_false")

    options = vars(parser.parse_args(argv))
    if pooled_decode and options.get("async_scheduling"):
        parser.error("Memcache Decode requires --no-async-scheduling")
    model_name = options.get("served_model_name")
    if model_name is not None and (not model_name.strip() or model_name.startswith("-")):
        parser.error("expected a model name after --served-model-name")
    return {key.replace("_", "-"): value for key, value in options.items()}


def merge_args(template, overrides):
    """Replace complete argv entries. Never reinterpret a value as shell code."""
    args = list(template)
    for key, value in overrides.items():
        flag = "--" + key
        if isinstance(value, bool):
            negative = "--" + SWITCHES[key]
            args = [arg for arg in args if arg not in (flag, negative, "--no-" + key)]
            args.append(flag if value else negative)
            continue
        if flag in args:
            index = args.index(flag)
            del args[index:index + 2]
        args.extend([flag, str(value)])
    return args


def validate_token_budget(args):
    # Compare the effective values, including defaults from the P/D template.
    budget = int(args[args.index("--max-num-batched-tokens") + 1])
    seqs = int(args[args.index("--max-num-seqs") + 1])
    if budget < seqs:
        sys.exit(f"[ERROR] --max-num-batched-tokens ({budget}) must be at least --max-num-seqs ({seqs})")
    if "--disable-chunked-prefill" in args:
        length = args[args.index("--max-model-len") + 1]
        if length.isdigit():
            tokens = int(length)
        else:
            units = {"k": 10**3, "m": 10**6, "g": 10**9, "t": 10**12,
                     "K": 2**10, "M": 2**20, "G": 2**30, "T": 2**40}
            tokens = int(length[:-1]) * units[length[-1]]
        if budget < tokens:
            sys.exit(f"[ERROR] --disable-chunked-prefill requires --max-num-batched-tokens ({budget}) "
                     f"to be at least --max-model-len ({length})")


def log_config(args, overrides):
    if "--data-parallel-rank" in args and args[args.index("--data-parallel-rank") + 1] != "0":
        return
    for name in ("max-model-len", "max-num-batched-tokens", "max-num-seqs", "block-size",
                 "gpu-memory-utilization", "kv-cache-memory-bytes"):
        value = args[args.index("--" + name) + 1]
        source = "cli" if name in overrides else "default"
        print(f"[CONFIG] --{name}={value} source={source}")
    spec = json.loads(args[args.index("--speculative-config") + 1])
    steps = spec.get("num_speculative_tokens")
    # Log flag names only for configs that may contain user-supplied strings.
    flags = [SWITCHES[name] if value is False else name for name, value in overrides.items()]
    print(f"[CONFIG] num_speculative_tokens={steps if type(steps) is int else 'unset'} "
          f"overrides={','.join(flags) or 'none'}", flush=True)


def main(argv):
    if not argv or argv[0] == "--help":
        return parse_overrides(["--help"])
    if argv[0] != "serve":
        # Preflight from entrypoint.sh, before launching any services.
        role, pooled, *tuning = argv
        parse_overrides(tuning, pooled_decode=role == "decode" and pooled == "1")
        return

    # Templates put the fixed arguments and defaults before the separator.
    split = argv.index("--")
    template = argv[:split]
    options = parse_overrides(argv[split + 1:], pooled_decode="--no-async-scheduling" in template)
    args = merge_args(template, options)
    validate_token_budget(args)
    log_config(args, options)
    os.execvp("vllm", ["vllm", *args])


if __name__ == "__main__":
    main(sys.argv[1:])
