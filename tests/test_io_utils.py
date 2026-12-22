"""Regression tests for storage utilities."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from neuron_proofreader.utils import io_util


class TestIoUtils(unittest.TestCase):
    """Check directory uploads without contacting S3."""

    def test_directory_upload(self):
        """Reuse one S3 client, preserve relative paths and report failures."""
        with TemporaryDirectory() as root, patch.object(
            io_util.boto3, "client"
        ) as client:
            folder = Path(root, "nested")
            folder.mkdir()
            files = [Path(root, "a"), folder / "b"]
            for path in files:
                path.touch()

            io_util.upload_dir_to_s3(root, "bucket", "out")
            client.assert_called_once_with("s3")
            upload = client.return_value.upload_file
            self.assertCountEqual(
                [call.args for call in upload.call_args_list],
                [
                    (str(files[0]), "bucket", "out/a"),
                    (str(files[1]), "bucket", "out/nested/b"),
                ],
            )
            upload.side_effect = OSError("upload failed")
            with self.assertRaisesRegex(OSError, "upload failed"):
                io_util.upload_dir_to_s3(root, "bucket", "out")
