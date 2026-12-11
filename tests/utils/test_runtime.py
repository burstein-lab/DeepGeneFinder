"""gene_finder.utils.runtime: the shared --device rule and logging setup of the CLIs."""

import logging
import unittest
from unittest import mock

import torch

from gene_finder.utils import runtime


class TorchDeviceTests(unittest.TestCase):
    def test_cpu_fallback_without_cuda(self):
        with mock.patch.object(torch.cuda, "is_available", return_value=False):
            self.assertEqual(runtime.torch_device("cuda"), torch.device("cpu"))
            self.assertEqual(runtime.torch_device("cuda:1"), torch.device("cpu"))
            self.assertEqual(runtime.torch_device(), torch.device("cpu"))
            self.assertEqual(runtime.torch_device("cpu"), torch.device("cpu"))

    def test_requested_device_with_cuda(self):
        with mock.patch.object(torch.cuda, "is_available", return_value=True):
            self.assertEqual(runtime.torch_device("cuda:1"), torch.device("cuda:1"))
            self.assertEqual(runtime.torch_device(), torch.device("cuda"))
            self.assertEqual(runtime.torch_device("cpu"), torch.device("cpu"))
            self.assertEqual(runtime.torch_device(None), torch.device("cpu"))


class ConfigureLoggingTests(unittest.TestCase):
    def test_format_and_level(self):
        with mock.patch.object(logging, "basicConfig") as bc:
            runtime.configure_logging("DEBUG")
        bc.assert_called_once_with(level="DEBUG", format=runtime.LOG_FORMAT)


if __name__ == "__main__":
    unittest.main()
