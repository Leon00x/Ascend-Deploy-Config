"""Run the sv034 shell templates without vLLM, devices, or network access."""

import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scriptsv034"


class EngineArguments(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.temp = Path(directory.name)
        self.env = {
            "PATH": os.pathsep.join([directory.name, str(Path(sys.executable).parent), os.environ["PATH"]]),
            "CAPTURE": str(self.temp / "argv"),
        }
        stub = self.temp / "vllm"
        stub.write_text('#!/bin/bash\nprintf "%s\\0" "$@" > "$CAPTURE"\n')
        stub.chmod(0o755)

    def engine(self, role, *overrides):
        args = (["0,1,2,3,4,5,6,7", "8001", "1", "0", "192.0.2.1", "29500", "2", "4"]
                if role == "p" else ["0,1", "8002", "4", "0", "192.0.2.2", "29500", "2", "1"])
        subprocess.run(["bash", SCRIPTS / f"run_dp_template_{role}.sh", *args, *overrides],
                       check=True, env=self.env, capture_output=True, timeout=10)
        argv = Path(self.env["CAPTURE"]).read_text().split("\0")[:-1]
        self.assertEqual(argv[:2], ["serve", "/sfs/model/weight"])
        result = {}
        i = 2
        while i < len(argv):
            flag = argv[i]
            self.assertTrue(flag.startswith("--"), flag)
            self.assertNotIn(flag, result)
            i += 1
            value = True
            if i < len(argv) and not argv[i].startswith("--"):
                value = json.loads(argv[i]) if flag.endswith("-config") else argv[i]
                i += 1
            result[flag] = value
        return result

    def test_guide_commands_match_defaults(self):
        guide = (ROOT / "deploy-guide-v034.md").read_text()
        examples = re.findall(r"^```bash\n(bash /sfs/scriptsv034/entrypoint.sh.*?)\n```", guide, re.M | re.S)
        self.assertEqual(len(examples), 2)
        for role, example in zip(("p", "d"), examples):
            with self.subTest(role=role):
                options = shlex.split(example.replace(chr(92) + "\n", ""))[2:]
                self.assertIn("--max-num-batched-tokens", options)
                self.assertEqual(self.engine(role, *options), self.engine(role))

    def test_scalar_and_switch_overrides(self):
        result = self.engine("d", "--max-num-seqs=80", "--max-num-seqs", "96",
                             "--enable-prefix-caching", "--no-async-scheduling")
        self.assertEqual(result["--max-num-seqs"], "96")
        self.assertEqual(result["--max-num-batched-tokens"], "512")
        self.assertNotIn("--no-enable-prefix-caching", result)
        self.assertIn("--enable-prefix-caching", result)
        self.assertNotIn("--async-scheduling", result)
        self.assertIn("--no-async-scheduling", result)

    def test_json_options_replace_entire_objects(self):
        configs = {
            "--speculative-config": {"method": "dspark", "num_speculative_tokens": 3},
            "--additional-config": {"ascend_compilation_config": {"enable_static_kernel": True}},
            "--compilation-config": {"mode": 0},
            "--engram-config": {"cpu_offload": False},
        }
        for role in ("p", "d"):
            defaults = self.engine(role)
            for flag, config in configs.items():
                with self.subTest(role=role, flag=flag):
                    result = self.engine(role, flag, json.dumps(config))
                    self.assertEqual(result, {**defaults, flag: config})

    def test_empty_json_and_repeated_options(self):
        result = self.engine("d", "--additional-config", '{"enable_cpu_binding":true}',
                             "--additional-config={}", "--speculative-config", "{}")
        self.assertEqual(result["--additional-config"], {})
        self.assertEqual(result["--speculative-config"], {})

    def test_pool_and_literal_values(self):
        self.env["MEMCACHE_KV_TRANSFER_CONFIG"] = '{"kv_connector":"MultiConnector"}'
        name = "demo $(echo must-stay-literal)"
        p = self.engine("p", "--disable-prefix-caching", "--served-model-name", name)
        self.assertNotIn("--enable-prefix-caching", p)
        self.assertIn("--disable-prefix-caching", p)
        self.assertEqual(p["--served-model-name"], name)
        d = self.engine("d", "--kv-cache-memory-bytes", "5000000000")
        self.assertEqual(d["--kv-transfer-config"], {"kv_connector": "MultiConnector"})
        self.assertEqual(d["--kv-cache-memory-bytes"], "5000000000")
        self.assertIn("--no-async-scheduling", d)

    def test_invalid_budget_fails_before_vllm(self):
        for role, flags, expected in (
            ("d", ["--max-num-batched-tokens", "4"], "--max-num-seqs (72)"),
            ("p", ["--max-num-seqs", "8193"], "--max-num-batched-tokens (8192)"),
            ("d", ["--disable-chunked-prefill"], "--max-model-len (1048576)"),
            ("p", ["--disable-chunked-prefill", "--max-num-batched-tokens", "8000",
                   "--max-model-len", "8K"], "--max-model-len (8K)"),
        ):
            with self.subTest(role=role, flags=flags):
                with self.assertRaises(subprocess.CalledProcessError) as error:
                    self.engine(role, *flags)
                self.assertIn(expected, error.exception.stderr.decode())
                self.assertFalse(Path(self.env["CAPTURE"]).exists())

    def test_budget_boundaries(self):
        self.engine("d", "--max-num-batched-tokens", "72")
        self.engine("p", "--disable-chunked-prefill", "--max-model-len", "8K")
        self.engine("p", "--disable-chunked-prefill", "--max-model-len", "8k",
                    "--max-num-batched-tokens", "8000")

    def test_invalid_flags_fail_before_discovery(self):
        self.env.update(NODE_ROLE="decode", ENABLE_MEMCACHE_POOL="1")
        for flags in (["--max-num-seqs", "0"], ["--gpu-memory-utilization=1.1"],
                      ["--additional-config", "[]"], ["--speculative-config", "oops"],
                      ["--async-scheduling"], ["--tensor-parallel-size", "1"], ["--port", "1"],
                      ["--max-num-batched-tokens"], ["--max-num-s", "20"]):
            with self.subTest(flags=flags):
                process = subprocess.run(["bash", SCRIPTS / "entrypoint.sh", *flags],
                                         env=self.env, text=True, capture_output=True, timeout=10)
                self.assertNotEqual(process.returncode, 0)
                self.assertIn("error:", process.stderr)
                self.assertNotIn("rank table", process.stderr.lower())
