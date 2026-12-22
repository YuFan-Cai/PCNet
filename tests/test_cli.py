"""Exercise the CLI using temporary synthetic data only."""
import contextlib
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

import predict
from pcnet import load_model


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.source = Path(tmp.name) / "input test.npz"
        self.dest = Path(tmp.name) / "output test.npz"
        self.data = {name: np.zeros((2, 16, 16), np.float32)
                     for name in ("pre_db", "post_db", "kl")}
        self.data.update(gsw=np.zeros((16, 16)), csef=np.zeros((16, 16, 16)))

    def cli(self, *flags):
        np.savez(self.source, **self.data)
        args = ["predict.py", str(self.source), str(self.dest), "--dataset", "urban", *flags]
        with patch.object(sys, "argv", args), contextlib.redirect_stderr(io.StringIO()):
            predict.main()

    def test_predict_and_refuse_overwrite(self):
        self.cli()
        with np.load(self.dest, allow_pickle=False) as result:
            self.assertEqual(set(result.files), {"initial", "probability", "flood"})
            self.assertEqual(result["flood"].shape, (16, 16))
        before = self.dest.read_bytes()
        with self.assertRaises(FileExistsError):
            self.cli()
        self.assertEqual(before, self.dest.read_bytes())

    def test_incomplete_and_ambiguous_inputs(self):
        with self.assertRaises(SystemExit):
            self.cli("--lookup")
        self.data["params"] = np.zeros((2, 2, 3, 16, 16))
        with self.assertRaises(SystemExit):
            self.cli()
        del self.data["params"], self.data["kl"]
        with self.assertRaises(SystemExit):
            self.cli()
        del self.data["csef"]
        with self.assertRaises(SystemExit):
            self.cli()
        self.assertFalse(self.dest.exists())

    def test_reject_object_array(self):
        self.data["gsw"] = np.array([None], dtype=object)
        with self.assertRaises(ValueError):
            self.cli()
        self.assertFalse(self.dest.exists())

    def test_digest_checked_before_loading(self):
        with patch.object(Path, "read_bytes", return_value=b"invalid checkpoint"), \
                patch("torch.load") as loader, self.assertRaisesRegex(ValueError, "SHA-256"):
            load_model("urban", 42)
        loader.assert_not_called()

    def test_missing_or_repeated_digest(self):
        line = "0" * 64 + "  weights/urban_42.pt\n"
        for manifest in ("", line + line):
            with patch.object(Path, "read_text", return_value=manifest), \
                    patch("torch.load") as loader, self.assertRaises(ValueError):
                load_model("urban", 42)
            loader.assert_not_called()


if __name__ == "__main__":
    unittest.main()
