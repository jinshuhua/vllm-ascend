# SPDX-License-Identifier: Apache-2.0

import os
import sys
import unittest
from unittest.mock import patch

from vllm_ascend.ops.mamba import ascend_scan


class TestMambaScanFastPath(unittest.TestCase):
    def setUp(self):
        ascend_scan._OP = None
        ascend_scan._OP_TRIED = False

    def tearDown(self):
        ascend_scan._OP = None
        ascend_scan._OP_TRIED = False

    def test_disabled_fast_path_returns_none(self):
        with patch.dict(os.environ, {"VLLM_ASCEND_MAMBA_FAST": "0"}):
            self.assertIsNone(ascend_scan.try_infiniops_scan(*([None] * 17)))

    def test_missing_extension_falls_back(self):
        with patch.dict(os.environ, {"VLLM_ASCEND_MAMBA_FAST": "1"}), patch.dict(
            sys.modules, {"vllm_ascend.vllm_ascend_C": None}
        ):
            self.assertIsNone(ascend_scan._get_op())


if __name__ == "__main__":
    unittest.main()
