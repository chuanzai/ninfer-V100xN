import hashlib
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.v100 import qwen4_download as dl


class DownloadTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.job = dl.ModelDownload(self.root)
        self.path = self.root / dl.BASE
        self.part = self.job.partial(self.path)
        files = patch.dict(dl.FILES, {dl.BASE: (6, hashlib.sha256(b'abcdef').hexdigest())})
        files.start()
        self.addCleanup(files.stop)

    def test_resume_from_mirror(self):
        self.part.write_bytes(b'abc')
        response = io.BytesIO(b'def')
        response.status = 206
        response.headers = {'Content-Range': 'bytes 3-5/6'}
        with patch.object(dl, 'urlopen', return_value=response) as get:
            self.job.fetch(self.root, dl.BASE, 'mirror')
        req = get.call_args.args[0]
        self.assertTrue(req.full_url.startswith('https://hf-mirror.com/'))
        self.assertEqual(req.get_header('Range'), 'bytes=3-')
        self.assertEqual(self.path.read_bytes(), b'abcdef')
        self.assertFalse(self.part.exists())
        self.assertEqual(self.job.status()['done'], 6)

    def test_corrupt_download_never_published(self):
        response = io.BytesIO(b'abcdeg')
        response.status = 200
        with patch.object(dl, 'urlopen', return_value=response), self.assertRaisesRegex(ValueError, 'SHA-256'):
            self.job.fetch(self.root, dl.BASE, 'hf')
        self.assertFalse(self.path.exists())
        self.assertFalse(self.part.exists())

    def test_insufficient_space_before_download(self):
        with patch.object(dl.shutil, 'which', return_value='/bin/zstd'), \
                patch.object(dl.shutil, 'disk_usage') as usage, patch.object(dl, 'urlopen') as get:
            usage.return_value.free = 100
            self.job.run(self.root, 'bf16', 'hf')
            self.assertIn('空间不足', self.job.status()['message'])
            get.assert_not_called()

    def test_existing_wrong_file_untouched(self):
        self.path.write_bytes(b'abcdefg')
        with self.assertRaises(ValueError):
            self.job.fetch(self.root, dl.BASE, 'hf')
        self.assertEqual(self.path.read_bytes(), b'abcdefg')

    def test_pause_and_reuse(self):
        self.part.write_bytes(b'abc')
        self.job.cancel()
        with self.assertRaises(InterruptedError):
            self.job.fetch(self.root, dl.BASE, 'hf')
        self.assertEqual(self.part.read_bytes(), b'abc')
        self.path.write_bytes(b'abcdef')
        with patch.object(dl, 'urlopen') as get:
            dl.ModelDownload(self.root).fetch(self.root, dl.BASE, 'hf')
            get.assert_not_called()

    def test_reuse_completed_bf16(self):
        with patch.dict(dl.FILES, {dl.QWEN4_INDEX: dl.FILES[dl.BASE]}):
            out = self.root / dl.QWEN4_INDEX
            out.write_bytes(b'abcdef')
            self.job.start(str(self.root), 'bf16', 'hf')
            self.job.worker.join(3)
            self.assertEqual(self.job.status()['path'], str(out))
            self.assertFalse(self.job.status()['active'])

    def test_full_model_without_patch_tools(self):
        response = io.BytesIO(b'abcdef')
        response.status = 200
        with patch.dict(dl.FILES, {dl.QWEN4_INDEX: dl.FILES[dl.BASE]}), \
                patch.object(dl.shutil, 'which', return_value=None), \
                patch.object(dl, 'urlopen', return_value=response) as get:
            self.job.run(self.root, 'direct', 'mirror')
            self.assertEqual(self.job.status()['phase'], '完成')
            self.assertEqual(get.call_count, 1)
            self.assertTrue(get.call_args.args[0].full_url.endswith('/' + dl.QWEN4_INDEX))
            self.assertEqual(list(self.root.iterdir()), [self.root / dl.QWEN4_INDEX])

    def test_invalid_source(self):
        with self.assertRaises(ValueError):
            self.job.start(str(self.root), 'bf16', 'unknown')
