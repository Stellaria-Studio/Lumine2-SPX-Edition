import tempfile
import unittest
import zipfile
from pathlib import Path

from stage_weights import stage
import test_weights


class StageTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.fixture = test_weights.LoadWeightsTests()
        self.addCleanup(self.fixture.doCleanups)
        self.fixture.setUp()
        self.manifest_sha = self.fixture.seal()
        self.archive = self.root / "input.zip"
        self.output = self.root / "output"

    def bundle(self, extra=None):
        with zipfile.ZipFile(self.archive, "w") as archive:
            for entry in self.fixture.root.iterdir():
                archive.write(entry, "model/" + entry.name)
            if extra is not None:
                archive.writestr(extra, b"x")
        return self.fixture.sha(self.archive.read_bytes())

    def test_stage(self):
        self.assertEqual(stage(self.archive, self.output, self.bundle("model/chat_template.jinja")), self.manifest_sha)
        self.assertTrue((self.output / self.fixture.shard.name).is_file())

    def test_wrong_hash(self):
        self.bundle()
        with self.assertRaisesRegex(ValueError, "trusted SHA"):
            stage(self.archive, self.output, "1" * 64)
        self.assertFalse(self.output.exists())

    def test_traversal(self):
        with self.assertRaisesRegex(ValueError, "ZIP member"):
            stage(self.archive, self.output, self.bundle("../x.json"))
        self.assertFalse(self.output.exists())

    def test_missing_shard(self):
        self.fixture.shard.unlink()
        with self.assertRaisesRegex(ValueError, "missing weight shard"):
            stage(self.archive, self.output, self.bundle())
        self.assertFalse(self.output.exists())
