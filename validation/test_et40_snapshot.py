"""CPU-only offline tests for the repair snapshot selector."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import nice_et40_snapshot as s


def split(count, prefix="model.safetensors"):
    files = [f"{prefix}-{i:05}-of-{count:05}.safetensors" for i in range(1, count+1)]
    mapping = {f"w{i}": filename for i, filename in enumerate(files)}
    mapping["other"] = files[0]
    return files, json.dumps({"weight_map": mapping}).encode()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class SnapshotTests(unittest.TestCase):
    def test_manifest(self):
        for count in (2, 4):
            for prefix in ("model", "model.safetensors"):
                files, idx = split(count, prefix)
                model = "qwen35_4b" if count == 2 else "qwen35_9b"
                listing = ["config.json", "tokenizer.json", s.INDEX] + files
                self.assertEqual(s._manifest(model, listing, lambda: idx), sorted(listing))
                with self.assertRaises(FileNotFoundError):
                    s._manifest(model, listing[:-1], lambda: idx)

    def test_invalid(self):
        files, idx = split(2)
        for value in (idx.replace(b"w1", b"w0"), idx.replace(b"model.", b"../model."),
                      idx.replace(b"00002-of", b"00003-of"), idx.replace(b"-of-00002", b"-of-00003")):
            with self.assertRaises(ValueError):
                s._shards(value)

    def test_single_and_binary(self):
        for key, weight in (("wavlm", s.BINARY), ("sam2", s.SINGLE)):
            files = ["config.json", "preprocessor_config.json", weight]
            self.assertEqual(s._manifest(key, files, None), sorted(files))
            with self.assertRaises(FileNotFoundError):
                s._manifest(key, files[1:], None)
        with self.assertRaises(FileNotFoundError):
            s._manifest("sam2", ["config.json", "preprocessor_config.json", s.BINARY], None)

    def test_cached_integrity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rev = "a"*40
            folder = root/"snapshots"/rev
            folder.mkdir(parents=True)
            (root/"blobs").mkdir()
            files, index = split(2)
            contents = {s.INDEX: index, "config.json": b"{}", "tokenizer.json": b"abc",
                        files[0]: b"a", files[1]: b"b"}
            for key, value in contents.items():
                blob = root/"blobs"/hashlib.sha256(value).hexdigest()
                blob.write_bytes(value)
                (folder/key).symlink_to(blob)
            w = SimpleNamespace(b=SimpleNamespace(sha=digest))
            params = w, "qwen35_4b", root, "rep", rev, []
            self.assertEqual(set(s._local(*params)["files"]), set(contents))
            with self.assertRaises(ValueError):
                s._local(*params, expected={"config.json": 1})
            (folder/files[0]).write_bytes(b"bad")
            with self.assertRaises(ValueError):
                s._local(*params)

    @patch.dict("os.environ", {"HF_HUB_OFFLINE": "0", "ET_CACHE_ONLY": "0"})
    @patch.object(s, "_roots", return_value=[])
    @patch.object(s, "_identity", return_value=("repo", "a"*40, []))
    @patch.object(s.time, "sleep")
    def test_retries_and_permissions(self, sleep, identity, roots):
        proxy = type("ProxyError", (Exception,), {})
        denied = type("HTTPError", (Exception,), {"response": SimpleNamespace(status_code=401)})
        with patch.dict(sys.modules, {"nice_et36_worker": Mock()}), patch.object(s, "_remote") as f:
            f.side_effect = proxy
            self.assertEqual(s.prepare("sam2")["state"], "network_pending")
            self.assertEqual(f.call_count, 3)
            self.assertEqual([c.args for c in sleep.call_args_list], [(5,), (10,)])
            f.reset_mock()
            f.side_effect = denied
            self.assertEqual(s.prepare("sam2")["state"], "access_denied")
            self.assertEqual(f.call_count, 1)
            for n in s.GATED:
                self.assertEqual(s.prepare(n)["state"], "access_denied")
            self.assertEqual(f.call_count, 1)


if __name__ == "__main__":
    unittest.main()
