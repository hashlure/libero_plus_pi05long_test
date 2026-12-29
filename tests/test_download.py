"""Check the release file selection with no Hub account or downloads."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from plus_eval import policy, prepare


class Download(unittest.TestCase):
    def test_only_inference_files_and_notices(self):
        download = Mock()
        hub = SimpleNamespace(snapshot_download=download)
        with TemporaryDirectory() as tmp, patch.dict(sys.modules, huggingface_hub=hub), \
                patch.object(policy, "verify_files") as check:
            root = Path(tmp)
            prepare.fetch_policy(root)
            check.assert_called_once_with(root)
        args = download.call_args.kwargs
        self.assertEqual(args["repo_id"], "tsingzeyong/pi05_libero_long")
        self.assertEqual(args["revision"], "c25c7975bbd57c9fa4cafc6ab4e7cf9bfa482196")
        self.assertEqual(set(args["allow_patterns"]), {
            "pi05_epoch_0050/config.json", "pi05_epoch_0050/model.safetensors",
            "pi05_oneshot_base/model.safetensors", "pi05_oneshot_base/paligemma_tokenizer.model",
            "pi05_oneshot_base/physical-intelligence/libero/norm_stats.json",
            "README.md", "LICENSES/*", "Notice.txt", "SHA256SUMS",
        })
