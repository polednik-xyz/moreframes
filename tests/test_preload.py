"""Loading ahead of the first preview. Run with: python -m unittest discover tests"""
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).parent.parent))
import engine  # noqa: E402
import worker  # noqa: E402


class Preload(unittest.TestCase):
    def setUp(self):
        self.made, self.broken = [], False
        test = self

        class Effect:
            def __init__(self, **options):
                test.made.append(self)

            def load(self):
                if test.broken:
                    raise RuntimeError("no memory")

            def close(self):
                pass

        anything = mock.MagicMock()
        nvvfx = types.SimpleNamespace(VideoSuperRes=Effect, QualityLevel=anything, ImageEncoding=anything)
        patched = mock.patch.dict(sys.modules, {"nvvfx": nvvfx})
        patched.start()
        self.addCleanup(patched.stop)
        self.addCleanup(engine.drop_keeper)
        self.worker = worker.Worker()

    def test_nothing_is_loaded_unasked(self):
        self.assertEqual(self.made, [])

    def test_loads_once(self):
        self.worker.preload()
        self.worker.preload()
        self.assertEqual(len(self.made), 1)

    def test_silent_when_loading_fails(self):
        self.broken = True
        self.worker.preload()
        self.assertIsNone(engine._keeper)

    def test_silent_without_the_library(self):
        sys.modules["nvvfx"] = None
        self.worker.preload()

    def test_never_waits_for_a_preview(self):
        with self.worker._model:
            self.worker.preload()  # would hang here if it waited
        self.assertEqual(self.made, [])


if __name__ == "__main__":
    unittest.main()
