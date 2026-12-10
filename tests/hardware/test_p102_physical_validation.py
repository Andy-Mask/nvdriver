"""Offline checks for the P102 harness. No CUDA/NVML/device opens."""
import argparse
import contextlib
import importlib.util
import io
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest import mock

path = Path(__file__).resolve().parents[2] / "tools/p102_physical_validation.py"
spec = importlib.util.spec_from_file_location("p102_validation", path)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

BDF = "0000:01:00.0"


class ValidationTests(unittest.TestCase):
    def test_bdf_normalization(self):
        self.assertEqual(m.bdf("00000000:01:00.0"), BDF)
        self.assertEqual(m.bdf("0000:AB:0C.1"), "0000:ab:0c.1")
        for value in ("01:00.0", "0000:01:00.8", "0000:01:00.0/"):
            with self.assertRaises(ValueError):
                m.bdf(value)

    def test_ptx_target(self):
        self.assertIn(b".target sm_61", m.PTX)
        self.assertIn(b".entry fill", m.PTX)
        self.assertIn(b".entry copy_peer", m.PTX)
        self.assertNotIn(b"sm_70", m.PTX)

    def test_live_requires_acknowledgement(self):
        args = ["probe", "--bdf", BDF, "--driver", "stock", "--stage", "single"]
        with mock.patch.object(m.sys, "argv", args), \
             mock.patch.object(m, "health") as health, \
             contextlib.redirect_stderr(io.StringIO()), \
             self.assertRaises(SystemExit) as exc:
            m.main()
        self.assertEqual(exc.exception.code, 2)
        health.assert_not_called()

    def test_nvdriver_needs_full_sha(self):
        args = ["probe", "--bdf", BDF, "--driver", "nvdriver", "--stage", "single",
                "--ack-risk", "--output", "/unused", "--driver-commit", "abcd"]
        with mock.patch.object(m.sys, "argv", args), \
             mock.patch.object(m, "health") as health, \
             contextlib.redirect_stderr(io.StringIO()), \
             self.assertRaises(SystemExit) as exc:
            m.main()
        self.assertEqual(exc.exception.code, 2)
        health.assert_not_called()

    def test_oops_blocks_gpu_work(self):
        with mock.patch.object(m, "Path") as path_mock, \
             mock.patch.object(m.subprocess, "run") as run:
            path_mock.return_value.read_text.return_value = "128"
            with self.assertRaisesRegex(RuntimeError, "taint"):
                m.health()
            run.assert_not_called()

    def test_stuck_task_blocks_gpu_work(self):
        with mock.patch.object(m, "Path") as path_mock, \
             mock.patch.object(m.subprocess, "run") as run:
            path_mock.return_value.read_text.return_value = "0"
            run.return_value.stdout = "42 D nv_open_q\n"
            with self.assertRaisesRegex(RuntimeError, "stuck GPU task"):
                m.health()

    def test_idle_parked_rs_thread_allowed(self):
        with mock.patch.object(m, "Path") as path_mock, \
             mock.patch.object(m.subprocess, "run") as run:
            path_mock.return_value.read_text.return_value = "0"
            run.return_value.stdout = "42 D nvidia_rs_rt0\n"
            self.assertEqual(m.health(), 0)

    def test_nvml_rejects_bad_vram(self):
        line = "00000000:01:00.0, P102-100, 580.196.07, 0, 0, 1, 4\n"
        with mock.patch.object(m, "health"), \
             mock.patch.object(m.subprocess, "run") as run, \
             mock.patch.object(m, "emit"):
            run.return_value = subprocess.CompletedProcess([], 0, line, "")
            with self.assertRaisesRegex(RuntimeError, "VRAM"):
                m.smi([BDF])
            self.assertEqual(run.call_count, 1)

    def test_nvml_accepts_correct_vram_and_no_compute_clients(self):
        line = "00000000:01:00.0, P102-100, 580.196.07, 10240, 96, 1, 4\n"
        with mock.patch.object(m, "health"), \
             mock.patch.object(m.subprocess, "run") as run, \
             mock.patch.object(m, "emit"):
            run.side_effect = [subprocess.CompletedProcess([], 0, line, ""),
                               subprocess.CompletedProcess([], 0, "", "")]
            m.smi([BDF])
            self.assertEqual(run.call_count, 2)

    def test_nvml_refuses_active_client(self):
        line = "00000000:01:00.0, P102-100, 580.196.07, 10240, 96, 1, 4\n"
        with mock.patch.object(m, "health"), \
             mock.patch.object(m.subprocess, "run") as run, \
             mock.patch.object(m, "emit"):
            run.side_effect = [subprocess.CompletedProcess([], 0, line, ""),
                               subprocess.CompletedProcess([], 0, "4242\n", "")]
            with self.assertRaisesRegex(RuntimeError, "compute clients"):
                m.smi([BDF])

    def test_timeout_records_pid_without_signalling(self):
        args = argparse.Namespace(bdf=[BDF], driver="stock", expect_gen=None,
                                  require_p2p=False, timeout=5, lockfd=99)
        with tempfile.TemporaryDirectory() as tmp, \
             mock.patch.object(m, "health"), \
             mock.patch.object(m, "check_driver"), \
             mock.patch.object(m, "emit"), \
             mock.patch.object(m.subprocess, "Popen") as popen:
            child = popen.return_value
            child.pid = 42
            child.wait.side_effect = subprocess.TimeoutExpired("probe", 5)
            with self.assertRaisesRegex(RuntimeError, "deadline exceeded"):
                m.run_child(args, Path(tmp), "single")
            self.assertIn("PID 42", (Path(tmp) / "STOPPED").read_text())
            child.kill.assert_not_called()
            child.terminate.assert_not_called()
            self.assertEqual(popen.call_args.kwargs["pass_fds"], (99,))

    def test_blocked_nccl_is_not_pass(self):
        args = argparse.Namespace(bdf=[BDF], driver="stock", expect_gen=None,
                                  require_p2p=False, timeout=5, lockfd=99)
        with tempfile.TemporaryDirectory() as tmp, \
             mock.patch.object(m, "health"), \
             mock.patch.object(m, "check_driver"), \
             mock.patch.object(m, "emit") as emit, \
             mock.patch.object(m.subprocess, "Popen") as popen:
            popen.return_value.wait.return_value = 77
            self.assertEqual(m.run_child(args, Path(tmp), "nccl",
                                         {"NCCL_P2P_DISABLE": "1"}), 77)
            self.assertEqual(emit.call_args.kwargs["status"], "BLOCKED")
            self.assertTrue((Path(tmp) / "nccl-host.log").exists())


if __name__ == "__main__":
    unittest.main()
