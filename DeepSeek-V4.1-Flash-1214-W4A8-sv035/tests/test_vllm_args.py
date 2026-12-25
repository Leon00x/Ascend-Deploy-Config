"""Run the sv035 shell templates without vLLM, devices, or network access."""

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
SCRIPTS = ROOT / "scriptsv035"


class EngineArguments(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.temp = Path(directory.name)
        self.env = {
            "PATH": os.pathsep.join([directory.name, str(Path(sys.executable).parent), os.environ["PATH"]]),
            "CAPTURE": str(self.temp / "argv"),
            "MODEL_PATH": "/sfs/model/weight",
        }
        stub = self.temp / "vllm"
        stub.write_text('#!/bin/bash\nprintf "%s\\0" "$@" > "$CAPTURE"\n'
                        'printf "%s" "$ACLNN_CACHE_LIMIT" > "$CAPTURE.aclnn"\n')
        stub.chmod(0o755)

    def argv(self, role, *overrides):
        args = (["0,1,2,3,4,5,6,7", "7100", "1", "0", "192.0.2.1", "12321", "2", "4", "1"]
                if role == "p" else ["0,1", "7100", "4", "0", "192.0.2.2", "12321", "2", "1", "1"])
        subprocess.run(["bash", SCRIPTS / f"run_dp_template_{role}.sh", *args, *overrides],
                       check=True, env=self.env, capture_output=True, timeout=10)
        argv = Path(self.env["CAPTURE"]).read_text().split("\0")[:-1]
        self.assertEqual(argv[:2], ["serve", self.env["MODEL_PATH"]])
        return argv

    def engine(self, role, *overrides):
        argv = self.argv(role, *overrides)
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

    def test_tp2_defaults(self):
        for role, pcp, budget, seqs, utilization in (("p", "4", "8192", "16", "0.92"),
                                                     ("d", "1", "512", "72", "0.95")):
            args = self.engine(role)
            self.assertEqual(args["--tensor-parallel-size"], "2")
            self.assertEqual(args["--prefill-context-parallel-size"], pcp)
            self.assertEqual(args["--pipeline-parallel-size"], "1")
            self.assertEqual(args["--max-num-batched-tokens"], budget)
            self.assertEqual(args["--max-num-seqs"], seqs)
            self.assertEqual(args["--gpu-memory-utilization"], utilization)
            self.assertNotIn("--kv-cache-memory-bytes", args)
            self.assertEqual(args["--engram-config"], {"cpu_offload": True, "dp_shared_memory": True})
            spec = {"method": "dspark", "num_speculative_tokens": 5}
            if role == "p":
                self.assertFalse(any(k.startswith("--data-parallel-") for k in args))
                self.assertIn("--enforce-eager", args)
                self.assertEqual(args["--additional-config"]["enable_fused_mc2"], 2)
            else:
                self.assertEqual(args["--data-parallel-size"], "4")
                self.assertNotIn("enable_fused_mc2", args["--additional-config"])
                self.assertEqual(args["--compilation-config"]["cudagraph_mode"], "FULL_DECODE_ONLY")
                spec["enforce_eager"] = False
            self.assertEqual(args["--speculative-config"], spec)

    def test_explicit_kv_budget_and_aclnn_override(self):
        for role in "pd":
            self.env.pop("ACLNN_CACHE_LIMIT", None)
            defaults = self.engine(role)
            self.assertEqual((self.temp / "argv.aclnn").read_text(), "100000")
            self.env["ACLNN_CACHE_LIMIT"] = "80000"
            result = self.engine(role, "--kv-cache-memory-bytes", "5500000000")
            self.assertEqual(result, {**defaults, "--kv-cache-memory-bytes": "5500000000"})
            self.assertEqual((self.temp / "argv.aclnn").read_text(), "80000")

    def test_default_probe_endpoints(self):
        curl = self.temp / "curl"
        curl.write_text('#!/bin/bash\necho "${!#}" >> "$CAPTURE"\necho 200\n')
        curl.chmod(0o755)
        capture = Path(self.env["CAPTURE"])
        for role, count in (("prefill", 1), ("decode", 4)):
            for probe in ("startup", "readiness", "liveness"):
                with self.subTest(role=role, probe=probe):
                    capture.write_text("")
                    subprocess.run(["bash", SCRIPTS / "check.sh", probe, role],
                                   check=True, env=self.env, capture_output=True, timeout=10)
                    urls = [f"http://127.0.0.1:{7100+i}/health" for i in range(count)]
                    if role == "prefill" and probe == "readiness":
                        urls.append("http://127.0.0.1:2999/healthcheck")
                    self.assertCountEqual(capture.read_text().splitlines(), urls)

    def test_guide_commands_match_defaults(self):
        guide = (ROOT / "deploy-guide-v035.md").read_text()
        examples = re.findall(r"^```bash\n(bash /sfs/scriptsv035/entrypoint.sh.*?)\n```", guide, re.M | re.S)
        self.assertEqual(len(examples), 2)
        for role, example in zip(("p", "d"), examples):
            with self.subTest(role=role):
                options = shlex.split(example.replace(chr(92) + "\n", ""))[2:]
                self.assertIn("--max-num-batched-tokens", options)
                self.assertEqual(self.engine(role, *options), self.engine(role))

    def test_missing_or_empty_model_path_stops_before_discovery(self):
        for role in ("prefill", "decode"):
            for value in (None, ""):
                with self.subTest(role=role, value=value):
                    env = dict(self.env, NODE_ROLE=role)
                    if value is None:
                        del env["MODEL_PATH"]
                    else:
                        env["MODEL_PATH"] = value
                    process = subprocess.run(["bash", SCRIPTS / "entrypoint.sh"], env=env,
                                             text=True, capture_output=True, timeout=10)
                    self.assertNotEqual(process.returncode, 0)
                    self.assertIn("MODEL_PATH is required", process.stderr)
                    self.assertNotIn("rank table", process.stderr.lower())

    def test_custom_model_path_is_one_argument(self):
        self.env["MODEL_PATH"] = "/custom mount/model"
        for role in ("p", "d"):
            self.argv(role)

    def test_obs_guide_uses_weight_mount(self):
        guide = (ROOT / "deploy-guide-v035.md").read_text()
        for section, role in enumerate(("p", "d"), start=2):
            with self.subTest(role=role):
                node = guide.split(f"## {section}. ")[1].split("\n## ")[0]
                row = next(line for line in node.splitlines() if line.startswith("| `MODEL_PATH` |"))
                self.assertIn("必填", row)
                self.assertIn("`/sfs/model/weight`", row)
                self.assertIn("`/weight/`", row)
                self.env["MODEL_PATH"] = "/weight/"
                commands = re.findall(r"^bash /code/entrypoint.sh .*$", node, re.M)
                self.assertEqual(len(commands), 1)
                self.assertEqual(self.engine(role, *shlex.split(commands[0])[2:]), self.engine(role))

    def test_scalar_and_switch_overrides(self):
        result = self.engine("d", "--max-num-seqs", "96",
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

    def test_passthrough_preserves_user_argv(self):
        flags = ["--max_num_seqs=80", "--new-option", "a b", "other", "--new-option",
                 "literal $HOME *", "--additional-config={}", "--future-switch", "-x", "-1"]
        for role in "pd":
            argv = self.argv(role, *flags)
            self.assertEqual(argv[-len(flags):], flags)
            self.assertNotIn("--max-num-seqs", argv)
            self.assertNotIn("--additional-config", argv)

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

    def test_pool_defaults_can_be_overridden(self):
        self.env["MEMCACHE_KV_TRANSFER_CONFIG"] = '{"kv_connector":"MultiConnector"}'
        for role in "pd":
            result = self.engine(role, "--kv-transfer-config", "{}", "--async-scheduling",
                                 "--enable-prefix-caching")
            self.assertEqual(result["--kv-transfer-config"], {})
            self.assertIn("--async-scheduling", result)
            self.assertNotIn("--no-async-scheduling", result)
            self.assertIn("--enable-prefix-caching", result)
            self.assertNotIn("--no-enable-prefix-caching", result)

    def test_validation_is_left_to_vllm(self):
        flags = ["--max-num-batched-tokens", "4", "--additional-config", "not json"]
        self.assertEqual(self.argv("d", *flags)[-len(flags):], flags)

    def test_topology_flags_fail_before_discovery(self):
        self.env.update(NODE_ROLE="decode", ENABLE_MEMCACHE_POOL="1")
        for flag in ("--tensor-parallel-size", "--data-parallel-size", "--prefill-context-parallel-size",
                     "--pipeline-parallel-size", "--data-parallel-rank", "--data-parallel-address",
                     "--data-parallel-rpc-port", "--port", "--tensor_parallel_size",
                     "-tp", "-dp", "-pcp", "-pp", "-dpn", "-dpa", "-dpp"):
            for flags in ([flag, "2"], [flag + "=2"]):
                with self.subTest(flags=flags):
                    process = subprocess.run(["bash", SCRIPTS / "entrypoint.sh", *flags],
                                             env=self.env, text=True, capture_output=True, timeout=10)
                    self.assertNotEqual(process.returncode, 0)
                    self.assertIn(flag + " is managed by the deployment", process.stderr)
                    self.assertNotIn("rank table", process.stderr.lower())
