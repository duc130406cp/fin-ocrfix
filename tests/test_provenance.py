"""Unit tests cho src/provenance.py: hash checkpoint cục bộ, môi trường kernel, tên chạy."""

from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import provenance  # noqa: E402


def make_checkpoint(directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "config.json").write_text('{"model_type": "t5"}\n', encoding="utf-8")
    (directory / "model.safetensors").write_bytes(b"\x00\x01weights")
    (directory / "tokenizer_config.json").write_text("{}\n", encoding="utf-8")
    (directory / "spiece.model").write_bytes(b"sp")
    return directory


class TestCheckpointFingerprint(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.ckpt = make_checkpoint(self.tmp / "ckpt")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_lists_sorted_relative_paths_with_sha256(self) -> None:
        files = provenance.checkpoint_files(self.ckpt)
        self.assertEqual(
            list(files),
            ["config.json", "model.safetensors", "spiece.model", "tokenizer_config.json"],
        )
        self.assertEqual(
            files["model.safetensors"], provenance.stream_hash(self.ckpt / "model.safetensors")
        )
        self.assertTrue(all(len(digest) == 64 for digest in files.values()))

    def test_weight_change_changes_fingerprint(self) -> None:
        before = provenance.checkpoint_fingerprint(self.ckpt)
        (self.ckpt / "model.safetensors").write_bytes(b"\x00\x01weightz")
        self.assertNotEqual(provenance.checkpoint_fingerprint(self.ckpt), before)

    def test_independent_of_location_and_training_state(self) -> None:
        before = provenance.checkpoint_fingerprint(self.ckpt)
        moved = self.tmp / "elsewhere" / "copy"
        shutil.copytree(self.ckpt, moved)
        (moved / "optimizer.pt").write_bytes(b"state")
        (moved / "trainer_state.json").write_text("{}", encoding="utf-8")
        (moved / "rng_state.pth").write_bytes(b"rng")
        (moved / "eval_results.json").write_text("{}", encoding="utf-8")
        (moved / "checkpoint-500").mkdir()
        (moved / "checkpoint-500" / "model.safetensors").write_bytes(b"old")
        self.assertEqual(provenance.checkpoint_fingerprint(moved), before)

    def test_adapter_files_in_subfolder_are_included(self) -> None:
        before = provenance.checkpoint_fingerprint(self.ckpt)
        (self.ckpt / "lora").mkdir()
        (self.ckpt / "lora" / "adapter_model.safetensors").write_bytes(b"lora")
        self.assertIn("lora/adapter_model.safetensors", provenance.checkpoint_files(self.ckpt))
        self.assertNotEqual(provenance.checkpoint_fingerprint(self.ckpt), before)

    def test_rejects_missing_or_empty_directory(self) -> None:
        with self.assertRaises(NotADirectoryError):
            provenance.checkpoint_files(self.tmp / "missing")
        (self.tmp / "empty").mkdir()
        with self.assertRaises(FileNotFoundError):
            provenance.checkpoint_files(self.tmp / "empty")

    def test_model_identity_hashes_only_local_paths(self) -> None:
        self.assertEqual(provenance.model_identity("Qwen/Qwen3.5-2B"), {})
        identity = provenance.model_identity(str(self.ckpt))
        self.assertEqual(identity, {"checkpoint_sha256": provenance.checkpoint_fingerprint(self.ckpt)})
        adapter = make_checkpoint(self.tmp / "adapter")
        with_adapter = provenance.model_identity("Qwen/Qwen3.5-2B", adapter)
        self.assertEqual(with_adapter["adapter"], str(adapter))
        self.assertEqual(with_adapter["adapter_sha256"], provenance.checkpoint_fingerprint(adapter))

    def test_training_manifest_is_read_from_checkpoint(self) -> None:
        self.assertIsNone(provenance.read_training_manifest("Qwen/Qwen3.5-2B"))
        self.assertIsNone(provenance.read_training_manifest(self.ckpt))
        manifest = {"base_model": "google/byt5-small", "seed": 42}
        (self.ckpt / provenance.TRAINING_MANIFEST).write_text(json.dumps(manifest), encoding="utf-8")
        self.assertEqual(provenance.read_training_manifest(self.ckpt), manifest)


class TestKernelEnvironment(unittest.TestCase):
    def test_pytorch_backend_when_no_kernel_package(self) -> None:
        with mock.patch.object(importlib.util, "find_spec", return_value=None):
            env = provenance.kernel_environment()
        self.assertEqual(env["kernel_backend"], "pytorch")
        self.assertEqual(env["kernel_packages"], {"fla": None, "causal_conv1d": None, "kernels": None})
        self.assertTrue(env["hub_kernels_disabled"])

    def test_reports_installed_packages(self) -> None:
        def fake_spec(name: str):
            return object() if name in ("fla", "causal_conv1d") else None

        versions = {"flash-linear-attention": "0.4.0", "causal-conv1d": "1.5.2"}
        with (
            mock.patch.object(importlib.util, "find_spec", side_effect=fake_spec),
            mock.patch.object(provenance.metadata, "version", side_effect=versions.__getitem__),
        ):
            env = provenance.kernel_environment()
        self.assertEqual(env["kernel_backend"], "fla+causal_conv1d")
        self.assertEqual(env["kernel_packages"]["fla"], "0.4.0")
        self.assertEqual(env["kernel_packages"]["causal_conv1d"], "1.5.2")

    def test_hub_kernels_follow_portable_options(self) -> None:
        with (
            mock.patch.object(provenance, "installed_version", return_value="1.0"),
            mock.patch.object(provenance, "portable_kernel_options", return_value={}),
        ):
            self.assertFalse(provenance.kernel_environment()["hub_kernels_disabled"])
        with (
            mock.patch.object(provenance, "installed_version", return_value="1.0"),
            mock.patch.object(
                provenance, "portable_kernel_options", return_value={"use_kernels": False}
            ),
        ):
            self.assertTrue(provenance.kernel_environment()["hub_kernels_disabled"])

    def test_run_provenance_keeps_v1_fields_and_adds_kernel_fields(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / "data.jsonl"
            data.write_text('{"id": "a"}\n', encoding="utf-8")
            info = provenance.run_provenance(data, ROOT / "src" / "run_llm.py", {"model_id": "m"})
        config = info["run_config"]
        for key in ("data_sha256_lf", "runner_sha256_lf", "shared_code_sha256_lf", "kernel_backend"):
            self.assertIn(key, config)
        self.assertIn("kernel_packages", config)
        self.assertIn("hub_kernels_disabled", config)
        self.assertEqual(config["model_id"], "m")
        self.assertEqual(info["run_fingerprint"], provenance.fingerprint(config))


class TestRunName(unittest.TestCase):
    def test_accepts_safe_names(self) -> None:
        for name in ("byt5-small-ft-s42", "qwen3.5-2b-strict+guard", "a"):
            self.assertEqual(provenance.validate_run_name(name), name)
        self.assertIsNone(provenance.validate_run_name(None))

    def test_rejects_names_that_break_stems(self) -> None:
        for name in ("", "Qwen", "a_b", "x/y", "-lead", "name\n", "tên"):
            with self.assertRaises(ValueError, msg=repr(name)):
                provenance.validate_run_name(name)


def git(cwd: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
        cwd=cwd, text=True, stderr=subprocess.STDOUT,
    )


@unittest.skipUnless(shutil.which("git"), "cần git")
class TestVerifyProtocol(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        tmp = Path(self._tmp.name)
        self.remote = tmp / "remote.git"
        self.repo = tmp / "repo"
        git(tmp, "init", "-q", "--bare", str(self.remote))
        git(tmp, "init", "-q", str(self.repo))
        (self.repo / "docs").mkdir()
        self.protocol = self.repo / provenance.PROTOCOL_FILE
        self.protocol.write_bytes("# Giao thức\r\nH1\r\n".encode("utf-8"))
        self.hash_file = self.repo / provenance.PROTOCOL_HASH_FILE
        self.hash_file.write_text(
            f"{provenance.file_hash(self.protocol)}  {provenance.PROTOCOL_FILE}\n", encoding="utf-8"
        )
        git(self.repo, "add", "-A")
        git(self.repo, "commit", "-q", "-m", "protocol")
        git(self.repo, "remote", "add", "origin", str(self.remote))

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def push(self) -> None:
        git(self.repo, "push", "-q", "origin", "HEAD:refs/heads/main")
        git(self.repo, "fetch", "-q", "origin")

    def test_accepts_pushed_protocol_with_matching_hash(self) -> None:
        self.push()
        info = provenance.verify_protocol(self.repo)
        self.assertEqual(info["protocol_sha256"], provenance.file_hash(self.protocol))
        self.assertEqual(info["protocol_commit"], git(self.repo, "rev-parse", "HEAD").strip())
        self.assertEqual(info["git_head"], info["protocol_commit"])

    def test_rejects_unpushed_protocol(self) -> None:
        with self.assertRaisesRegex(provenance.ProtocolMismatch, "remote"):
            provenance.verify_protocol(self.repo)

    def test_rejects_edited_protocol(self) -> None:
        self.push()
        self.protocol.write_text("# Giao thức\nH1 sửa\n", encoding="utf-8")
        with self.assertRaisesRegex(provenance.ProtocolMismatch, "khác"):
            provenance.verify_protocol(self.repo)

    def test_rejects_uncommitted_change_even_with_updated_hash(self) -> None:
        self.push()
        self.protocol.write_text("# Giao thức\nH1 sửa\n", encoding="utf-8")
        self.hash_file.write_text(provenance.file_hash(self.protocol) + "\n", encoding="utf-8")
        with self.assertRaisesRegex(provenance.ProtocolMismatch, "chưa commit"):
            provenance.verify_protocol(self.repo)

    def test_rejects_missing_or_malformed_hash(self) -> None:
        self.push()
        self.hash_file.write_text("not-a-hash\n", encoding="utf-8")
        with self.assertRaisesRegex(provenance.ProtocolMismatch, "SHA-256"):
            provenance.verify_protocol(self.repo)
        self.hash_file.unlink()
        with self.assertRaisesRegex(provenance.ProtocolMismatch, "Thiếu"):
            provenance.verify_protocol(self.repo)


class TestTestAccessLog(unittest.TestCase):
    def test_appends_json_lines_with_lf(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "v2" / "test_access.log"
            provenance.log_test_access({"tool": "a", "event": "start"}, log)
            provenance.log_test_access({"tool": "a", "event": "done"}, log)
            raw = log.read_bytes()
        self.assertNotIn(b"\r", raw)
        entries = [json.loads(line) for line in raw.decode("utf-8").splitlines()]
        self.assertEqual([e["event"] for e in entries], ["start", "done"])
        self.assertIn("time_utc", entries[0])
        self.assertIn("host", entries[0])


class FakeGatedDeltaNet:
    pass


class FakeModel:
    def __init__(self, device: str, layers: int, use_kernels: bool = False) -> None:
        self.device_type = device
        self.layers = layers
        self.use_kernels = use_kernels

    def modules(self):
        return [object(), *(FakeGatedDeltaNet() for _ in range(self.layers))]

    def parameters(self):
        return iter([mock.Mock(device=mock.Mock(type=self.device_type))])


class TestModelKernelBackend(unittest.TestCase):
    def test_not_applicable_without_linear_attention(self) -> None:
        info = provenance.model_kernel_backend(FakeModel("cuda", 0))
        self.assertEqual(info["model_kernel_backend"], "not_applicable")
        self.assertEqual(provenance.model_kernel_backend(None), {"model_kernel_backend": None})

    def test_cpu_always_uses_pytorch_path(self) -> None:
        with mock.patch.object(provenance, "importable", return_value=True):
            info = provenance.model_kernel_backend(FakeModel("cpu", 18))
        self.assertEqual(info["model_kernel_backend"], "pytorch")
        self.assertEqual(info["linear_attention_layers"], 18)

    def test_cuda_uses_importable_packages(self) -> None:
        with mock.patch.object(provenance, "importable", side_effect=lambda name: name == "fla"):
            self.assertEqual(
                provenance.model_kernel_backend(FakeModel("cuda", 2))["model_kernel_backend"], "fla"
            )
        with mock.patch.object(provenance, "importable", return_value=True):
            info = provenance.model_kernel_backend(FakeModel("cuda", 2, use_kernels=True))
        self.assertEqual(info["model_kernel_backend"], "hub+fla+causal_conv1d")
        with mock.patch.object(provenance, "importable", return_value=False):
            info = provenance.model_kernel_backend(FakeModel("cuda", 2))
        self.assertEqual(info["model_kernel_backend"], "pytorch")

    @unittest.skipUnless(importlib.util.find_spec("torch"), "cần torch")
    def test_real_qwen3_5_text_model_on_cpu(self) -> None:
        import torch
        import transformers

        if not hasattr(transformers, "Qwen3_5ForCausalLM"):
            self.skipTest("transformers chưa có Qwen3.5")
        config = transformers.Qwen3_5TextConfig(
            vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
            num_attention_heads=2, num_key_value_heads=1, head_dim=16,
            linear_num_key_heads=2, linear_num_value_heads=2, linear_key_head_dim=8,
            linear_value_head_dim=8, layer_types=["linear_attention", "full_attention"],
        )
        torch.manual_seed(0)
        model = transformers.Qwen3_5ForCausalLM(config)
        info = provenance.model_kernel_backend(model)
        self.assertEqual(info["linear_attention_layers"], 1)
        self.assertEqual(info["model_kernel_backend"], "pytorch")
        self.assertEqual(info["model_device"], "cpu")


if __name__ == "__main__":
    unittest.main()
