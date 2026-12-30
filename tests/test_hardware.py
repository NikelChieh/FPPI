"""Tests never access a physical GPU. Run with unittest discover -s tests."""
import contextlib
import json
import os
from pathlib import Path
from subprocess import TimeoutExpired, CompletedProcess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from fppi.core import hardware as guard


GPU0 = "GPU-11111111-1111-1111-1111-111111111111"
GPU1 = "GPU-22222222-2222-2222-2222-222222222222"
CONFIG = dict(gpu_index=1, gpu_uuid=GPU1, min_ram_gib=12, min_disk_gib=15, min_vram_mib=23000)
GPUS = f"0, {GPU0}, 24564, 18224, 45\n1, {GPU1}, 24564, 24300, 0\n"


class TestGpuGuard(unittest.TestCase):
    def setUp(self):
        self.stack = contextlib.ExitStack()
        self.addCleanup(self.stack.close)
        self.work = Path(self.stack.enter_context(TemporaryDirectory())) / "work"
        self.stack.enter_context(patch.dict(os.environ, {}, clear=True))
        self.stack.enter_context(patch.object(guard, "_ram_bytes", return_value=18 << 30))
        self.stack.enter_context(patch.object(guard, "_disk_bytes", return_value=100 << 30))
        self.processes = f"{GPU0}, 456484, 2036\n"
        self.cards = GPUS
        self.cmds = []
        self.stack.enter_context(patch.object(guard.subprocess, "run", side_effect=self.mock_query))
        self.locks = []
        self.stack.enter_context(patch.object(guard, "_lock", side_effect=self.mock_lock))

    @contextlib.contextmanager
    def mock_lock(self, path):
        self.locks.append(path)
        try:
            yield
        finally:
            self.locks.remove(path)

    def mock_query(self, cmd, **kwargs):
        self.assertEqual(cmd[0], "nvidia-smi")
        self.assertTrue(kwargs["check"])
        self.assertGreater(kwargs["timeout"], 0)
        self.cmds.append(cmd)
        output = self.processes if "--query-compute-apps=" in cmd[1] else self.cards
        return CompletedProcess(cmd, 0, stdout=output, stderr="")

    def test_status_is_read_only_and_other_card_can_be_busy(self):
        snapshot = guard.status(CONFIG, self.work)
        json.dumps(snapshot)
        self.assertEqual(snapshot["blockers"], [])
        self.assertEqual(snapshot["processes"][0]["pid"], 456484)
        self.assertFalse(self.work.exists())
        self.assertEqual(len(self.cmds), 2)

    def test_low_resources_and_busy_target_all_reported(self):
        self.cards = GPUS.replace("24300", "21712")
        self.processes += f"{GPU1}, 468455, 2244\n"
        with patch.object(guard, "_ram_bytes", return_value=10577 << 20), \
                patch.object(guard, "_disk_bytes", return_value=10 << 30):
            report = guard.status(CONFIG, self.work)
            self.assertEqual(len(report["blockers"]), 4)
        with self.assertRaisesRegex(RuntimeError, "468455"), guard.reserve(CONFIG, self.work):
            self.fail("Foreign process must prevent reservation")
        self.assertFalse(self.work.exists())

    def test_rejects_invalid_configs_and_ddp(self):
        for extra in ({"gpu_index": 0}, {"gpu_index": True}, {"gpu_index": "0,1"},
                      {"min_ram_gib": float("nan")}, {"min_disk_gib": 0},
                      {"gpu_uuid": GPU0}, {"gpu_uuid": ""}):
            self.assertTrue(guard.status({**CONFIG, **extra}, self.work)["blockers"])
        for key, value in (("CUDA_VISIBLE_DEVICES", "0,1"), ("CUDA_VISIBLE_DEVICES", "0"),
                           ("WORLD_SIZE", "2"), ("RANK", "0"), ("LOCAL_RANK", "0")):
            with patch.dict(os.environ, {key: value}):
                self.assertTrue(guard.status(CONFIG, self.work)["blockers"])

    def test_fail_closed_when_driver_or_os_probe_fails(self):
        for fault in (FileNotFoundError("smi"), TimeoutExpired("smi", 8)):
            with patch.object(guard.subprocess, "run", side_effect=fault):
                self.assertTrue(guard.status(CONFIG, self.work)["blockers"])
        for row in (f"{GPU1}, 45, N/A", "unknown, 1, 9", "warning"):
            self.processes = row
            self.assertTrue(guard.status(CONFIG, self.work)["blockers"])
        self.processes = ""
        for output in ("", GPUS + GPUS, GPUS.replace("24300", "N/A")):
            self.cards = output
            self.assertTrue(guard.status(CONFIG, self.work)["blockers"])
        self.cards = GPUS
        with patch.object(guard, "_ram_bytes", side_effect=OSError("proc unavailable")):
            self.assertTrue(guard.status(CONFIG, self.work)["blockers"])

    def test_after_lock_race_cancels_without_changing_environment(self):
        with patch.object(guard, "_processes", side_effect=[[], [{"uuid": GPU1, "pid": 123}]]):
            with self.assertRaisesRegex(RuntimeError, "123"), guard.reserve(CONFIG, self.work):
                self.fail("An intervening GPU user must prevent admission")
        self.assertEqual(self.locks, [])
        self.assertNotIn("CUDA_VISIBLE_DEVICES", os.environ)

    def test_locked_pin_and_exception_cleanup(self):
        os.environ["CUDA_VISIBLE_DEVICES"] = "1"
        with self.assertRaisesRegex(ValueError, "training stopped"):
            with guard.reserve(CONFIG, self.work) as info:
                self.assertFalse(info["blockers"])
                self.assertEqual(len(self.locks), 2)
                self.assertIn(GPU1, str(self.locks[0]))
                self.assertEqual(self.locks[1].parent, self.work.resolve())
                self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], GPU1)
                self.assertEqual(os.environ["YOLO_AUTOINSTALL"], "false")
                self.assertEqual(os.environ["YOLO_OFFLINE"], "true")
                raise ValueError("training stopped")
        self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "1")
        self.assertNotIn("YOLO_OFFLINE", os.environ)
        self.assertEqual(self.locks, [])

    @unittest.skipUnless(sys.platform.startswith("linux"), "requires Linux flock")
    def test_two_real_contenders_and_reacquisition(self):
        lock = self.work.parent / "test.lock"
        with REAL_LOCK(lock):
            with self.assertRaises(RuntimeError), REAL_LOCK(lock):
                self.fail("lock contention must block")
        with REAL_LOCK(lock):
            self.assertTrue(lock.is_file())


REAL_LOCK = guard._lock
if __name__ == "__main__":
    unittest.main()
