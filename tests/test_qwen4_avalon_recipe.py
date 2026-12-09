"""Offline contract tests for the pinned, unqualified Qwen4 Avalon candidate.

These tests parse files and run ``sh -n`` only.  They never start Docker, touch
a GPU, load the model, read a credential file, or contact an external network.
The literal ``/models`` host path and the model byte sizes are configuration
text; this module never stats the host model tree.
"""
from __future__ import annotations

import json
from pathlib import Path
import re
import shutil
import subprocess
import unittest

import yaml


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
RECIPE_DIR = ROOT / "recipes" / "archlinux" / "qwen4-avalon"
RECIPE = RECIPE_DIR / "compose.yaml"
TARGET = RECIPE_DIR / "coolify.json"
DOCKERFILE = ROOT / "Dockerfile.qwen4-avalon"
LAUNCHER = SCRIPTS / "serve-qwen4-avalon.sh"
TEST_FILE = Path(__file__).resolve()

AVALON_COMMIT = "9c7ae989ac20569224b4a7e0b8a3800b6c177de2"
ROCM_URL = (
    "https://stable.repo.amd.com/rocm/core/tarball/"
    "therock-dist-linux-gfx110X-all-10.2.0.tar.gz"
)
ROCM_BYTES = "2845535074"
ROCM_SHA256 = "b44d68543cd33d4fa85ecbb386c1ef56177508f7fb3e9feb63857db37e4f4fca"
SERVICE_UUID = "7apmlm8onj5j6qzy9gfrnrwr"
MODEL_SOURCE = "/home/ash/models/qwen4-avalon"
IMAGE_TAG = "qwen4-candidate:avalon-9c7ae98-gfx1100"

SHARD_SIZES = {
    "Qwen4-35B-A3B-Avalon-IQ4K-00001-of-00003.gguf": "12340568928",
    "Qwen4-35B-A3B-Avalon-IQ4K-00002-of-00003.gguf": "11427773088",
    "Qwen4-35B-A3B-Avalon-IQ4K-00003-of-00003.gguf": "15360344256",
    "MTP/mtp-Qwen4-35B-A3B-shared-Q8_0.gguf": "926117632",
}


class DockerfileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text = DOCKERFILE.read_text()

    def test_rocm_archive_is_pinned_and_verified(self):
        self.assertIn(ROCM_URL, self.text)
        self.assertIn(f"ROCM_BYTES={ROCM_BYTES}", self.text)
        self.assertIn(f"ROCM_SHA256={ROCM_SHA256}", self.text)
        self.assertIn("sha256sum -c -", self.text)
        self.assertIn("stat -c%s", self.text)
        self.assertIn("therock-dist-linux-gfx110X-all-10.2.0.tar.gz", self.text)

    def test_avalon_source_is_pinned_to_a_commit(self):
        self.assertIn("git checkout \"${AVALON_COMMIT}\"", self.text)
        self.assertIn(AVALON_COMMIT, self.text)
        self.assertIn('test "$(git rev-parse HEAD)" = "${AVALON_COMMIT}"',
                      self.text)
        self.assertIn("https://github.com/freriadoc/Avalon", self.text)

    def test_gfx1100_hip_build_matches_the_documented_hand_build(self):
        for flag in (
            "-DGGML_HIP=ON",
            "-DAMDGPU_TARGETS=gfx1100",
            "-DCMAKE_BUILD_TYPE=Release",
            "-DCMAKE_PREFIX_PATH=/opt/rocm",
            "-DCMAKE_C_COMPILER=/opt/rocm/bin/amdclang",
            "-DCMAKE_CXX_COMPILER=/opt/rocm/bin/amdclang++",
            "-DCMAKE_HIP_COMPILER=/opt/rocm/lib/llvm/bin/clang++",
            '-DCMAKE_HIP_FLAGS="-isystem /opt/rocm/include"',
        ):
            with self.subTest(flag=flag):
                self.assertIn(flag, self.text)
        self.assertIn("--target llama-server", self.text)
        self.assertIn("cmake --build", self.text)

    def test_the_runtime_carries_the_server_not_a_model(self):
        self.assertIn("COPY --from=engine /src/build/bin/ /opt/avalon/",
                      self.text)
        self.assertIn("LD_LIBRARY_PATH=/opt/rocm/lib:/opt/rocm/lib/omp:/opt/avalon",
                      self.text)
        self.assertNotIn("COPY Qwen4-", self.text)
        self.assertNotIn(".generated", self.text)
        self.assertNotIn(".scratch", self.text)
        self.assertNotIn("COPY models", self.text)

    def test_runtime_prunes_the_compiler_and_keeps_the_kernels(self):
        for kept in (
            "/opt/rocm/lib/libamdhip64.so.7",
            "/opt/rocm/lib/libamd_comgr.so.3",
            "/opt/rocm/lib/libhsa-runtime64.so.1",
            "/opt/rocm/lib/librocblas.so.5",
            "/opt/rocm/lib/libhipblaslt.so.1",
            "/opt/rocm/lib/rocblas/library",
        ):
            with self.subTest(kept=kept):
                self.assertIn(kept, self.text)
        self.assertIn("rm -rf /opt/rocm/llvm", self.text)

    def test_no_secret_or_gpu_work_at_build_time(self):
        self.assertNotIn("API_KEY=", self.text)
        self.assertNotIn("--api-key ", self.text)
        self.assertNotRegex(self.text, r"curl[^\n|]*\|\s*(?:ba)?sh\b")
        self.assertIn("--version 2>&1", self.text)
        self.assertIn("EXPOSE 8080", self.text)
        self.assertIn("HEALTHCHECK", self.text)
        self.assertIn("STOPSIGNAL SIGTERM", self.text)
        self.assertIn('ENTRYPOINT ["/usr/local/bin/serve-qwen4-avalon"]',
                      self.text)


class LauncherTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text = LAUNCHER.read_text()

    def test_shell_syntax_is_valid(self):
        shell = shutil.which("sh")
        self.assertIsNotNone(shell)
        completed = subprocess.run([shell, "-n", str(LAUNCHER)],
                                   capture_output=True, text=True)
        self.assertEqual(completed.returncode, 0, completed.stderr)

    def test_model_layout_and_exact_sizes_are_pinned(self):
        self.assertIn("MODELS=/models", self.text)
        for name, size in SHARD_SIZES.items():
            with self.subTest(name=name):
                self.assertIn(name, self.text)
                self.assertIn(size, self.text)
        self.assertIn("stat -c %s", self.text)
        self.assertIn("Model file size mismatch", self.text)

    def test_single_slot_262144_profile(self):
        for flag in (
            "--cache-ram 0",
            "--ctx-size 262144",
            "--parallel 1",
            "--batch-size 32768",
            "--ubatch-size 32768",
            "--flash-attn on",
            "--cache-type-k q8_0",
            "--cache-type-v q4_0",
            "--spec-type draft-mtp",
            "--spec-draft-n-max 2",
            "--spec-draft-vocab \"$DRAFT_VOCAB\"",
            "--spec-draft-ubatch-size 1024",
            "--cache-type-k-draft q8_0",
            "--cache-type-v-draft q8_0",
            "--metrics",
            "--slots",
        ):
            with self.subTest(flag=flag):
                self.assertIn(flag, self.text)

    def test_alias_and_loopback_binding_are_fixed(self):
        self.assertIn("--alias qwen4-35b-a3b", self.text)
        self.assertIn("--host 0.0.0.0 --port 8080", self.text)

    def test_only_the_serve_marker_is_accepted(self):
        self.assertIn("only --serve is accepted", self.text)
        self.assertIn('"$1" = "--serve"', self.text)

    def test_bearer_never_reaches_the_process_list(self):
        self.assertIn("--api-key-file /run/llm-api-key", self.text)
        self.assertNotIn("--api-key \"$API_KEY\"", self.text)
        self.assertIn("printf '%s\\n' \"$API_KEY\" > /run/llm-api-key", self.text)
        self.assertIn("unset API_KEY", self.text)
        self.assertIn('set -eu', self.text)

    def test_expert_cache_floor_is_the_measured_qwen4_value(self):
        self.assertIn("GGML_CUDA_MOE_CACHE_MIN_EXPERT_KB", self.text)
        self.assertIn("256", self.text)


class ComposeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text = RECIPE.read_text()
        cls.compose = yaml.safe_load(cls.text)
        cls.service = cls.compose["services"]["inkling"]

    def test_one_service_for_the_existing_target(self):
        self.assertEqual(set(self.compose["services"]), {"inkling"})
        self.assertNotIn("networks", self.compose)
        self.assertNotIn("labels", self.service)
        self.assertNotIn("network_mode", self.service)
        self.assertTrue(TARGET.is_file())
        self.assertNotIn(".generated", self.text)
        self.assertNotIn("18081", self.text)

    def test_image_build_and_launch_are_pinned(self):
        self.assertEqual(self.service["image"], IMAGE_TAG)
        self.assertEqual(self.service["pull_policy"], "never")
        self.assertEqual(self.service["build"]["context"], "../../..")
        self.assertEqual(self.service["build"]["dockerfile"],
                         "Dockerfile.qwen4-avalon")
        self.assertEqual(self.service["entrypoint"],
                         ["/usr/local/bin/serve-qwen4-avalon"])
        self.assertEqual(self.service["command"], ["--serve"])
        self.assertEqual(self.service["restart"], "unless-stopped")
        self.assertEqual(self.service["stop_grace_period"], "5m")

    def test_healthcheck_uses_the_server_readiness_endpoint(self):
        healthcheck = self.service["healthcheck"]
        self.assertEqual(healthcheck["test"][0], "CMD")
        self.assertIn("http://127.0.0.1:8080/health", healthcheck["test"])
        self.assertEqual(healthcheck["interval"], "30s")
        self.assertEqual(healthcheck["start_period"], "30m")
        self.assertEqual(healthcheck["retries"], 3)

    def test_devices_limits_and_memlock(self):
        self.assertEqual(self.service["devices"], ["/dev/kfd", "/dev/dri"])
        self.assertEqual(self.service["group_add"], ["985", "989"])
        self.assertEqual(self.service["shm_size"], "1gb")
        self.assertEqual(self.service["mem_limit"], "40g")
        self.assertEqual(self.service["memswap_limit"], "40g")
        self.assertEqual(self.service["cpu_shares"], 512)
        self.assertEqual(self.service["ulimits"]["memlock"],
                         {"soft": -1, "hard": -1})

    def test_only_the_bearer_and_fixed_pins_are_environment(self):
        environment = self.service["environment"]
        self.assertEqual(set(environment), {
            "API_KEY", "ROCR_VISIBLE_DEVICES",
            "GGML_CUDA_MOE_CACHE_MIN_EXPERT_KB",
            "TOTAL_CONTEXT", "PARALLEL", "KV_UNIFIED"})
        self.assertEqual(environment["API_KEY"], "${API_KEY:?set API_KEY}")
        self.assertEqual(environment["ROCR_VISIBLE_DEVICES"], "0")
        self.assertEqual(environment["GGML_CUDA_MOE_CACHE_MIN_EXPERT_KB"],
                         "256")
        self.assertEqual(environment["TOTAL_CONTEXT"], "262144")
        self.assertEqual(environment["PARALLEL"], "1")
        self.assertEqual(environment["KV_UNIFIED"], "0")

    def test_model_mount_is_read_only_and_never_created(self):
        volumes = self.service["volumes"]
        self.assertEqual(len(volumes), 1)
        volume = volumes[0]
        self.assertEqual(volume["type"], "bind")
        self.assertEqual(volume["source"], MODEL_SOURCE)
        self.assertEqual(volume["target"], "/models")
        self.assertTrue(volume["read_only"])
        self.assertFalse(volume["bind"]["create_host_path"])

    def test_single_diagnostics_port_is_loopback_only(self):
        self.assertEqual(self.service["ports"], ["127.0.0.1:18080:8080"])
        self.assertEqual(self.service["expose"], ["8080"])
        self.assertEqual(self.service["tmpfs"], ["/run:size=1m,mode=0700"])

    def test_logging_is_bounded(self):
        logging = self.service["logging"]
        self.assertEqual(logging["driver"], "json-file")
        self.assertEqual(logging["options"]["max-size"], "10m")
        self.assertEqual(logging["options"]["max-file"], "3")


class CoolifyTargetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.target = json.loads(TARGET.read_text())

    def test_target_is_the_existing_single_service(self):
        self.assertEqual(self.target["schema_version"], 1)
        self.assertEqual(self.target["service_uuid"], SERVICE_UUID)
        self.assertEqual(self.target["service_name"], "inkling")
        self.assertEqual(self.target["container_name"],
                         f"inkling-{SERVICE_UUID}")

    def test_route_and_local_url_are_unchanged(self):
        self.assertEqual(self.target["domain"], "http://llm.ash-siddiqui.com")
        self.assertEqual(self.target["local_url"], "http://127.0.0.1:18080")
        self.assertEqual(self.target["api_url"], "http://127.0.0.1:8000/api/v1")

    def test_image_is_a_pinned_digest(self):
        self.assertRegex(self.target["image_id"], r"^sha256:[0-9a-f]{64}$")


class ScopeTests(unittest.TestCase):
    def test_expected_files_exist(self):
        for path in (DOCKERFILE, LAUNCHER, RECIPE, TARGET, TEST_FILE):
            with self.subTest(path=path):
                self.assertTrue(path.is_file())

    def test_no_credential_values_are_committed(self):
        self.assertIn('API_KEY: "${API_KEY:?set API_KEY}"', RECIPE.read_text())
        for path in (DOCKERFILE, LAUNCHER, TARGET):
            with self.subTest(path=path):
                text = path.read_text()
                self.assertNotRegex(text, r"\bsk-[A-Za-z0-9]")
                self.assertNotRegex(text, r"Bearer\s+[A-Za-z0-9]")


if __name__ == "__main__":
    unittest.main()
