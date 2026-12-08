# SPDX-License-Identifier: AGPL-3.0-only

import unittest
from compare_e2e import SCHEMA,compare


def fixture(runner, speed=1, emitted=65):
    return dict(schema=SCHEMA, runner=runner, device="same test driver and RTX 5070",
                build_sha256=("c" if runner=="sdk" else "d")*64,model_sha256="e"*64,
                samples=[dict(request_sha256="a"*64,generated_tokens=emitted,
                              wall_ms=ms*speed,cold=i==0,complete=True,ok=True)
                         for i,ms in enumerate([4500,1000,1100,1200])])


class Compare(unittest.TestCase):
    def test_pass_and_fail_with_same_work(self):
        sdk=fixture("sdk")
        self.assertTrue(compare(sdk,fixture("standalone",1.10),max_warm_ratio=1.15)["passed"])
        self.assertFalse(compare(sdk,fixture("standalone",1.20),max_warm_ratio=1.15)["passed"])
        candidate=fixture("standalone")
        candidate["samples"][-1]["wall_ms"]=2000
        self.assertFalse(compare(sdk,candidate,max_warm_ratio=1.15)["passed"])

    def test_reject_short_generation_or_failed_run(self):
        sdk=fixture("sdk")
        shorter=fixture("standalone",emitted=15)
        with self.assertRaisesRegex(ValueError, "token counts"):
            compare(sdk,shorter,max_warm_ratio=1.15)
        shorter["samples"][-1]["ok"]=False
        with self.assertRaisesRegex(ValueError, "failed"):
            compare(sdk,shorter,max_warm_ratio=1.15)

    def test_reject_changed_fixture(self):
        candidate=fixture("standalone")
        candidate["model_sha256"]="f"*64
        with self.assertRaisesRegex(ValueError, "same weights"):
            compare(fixture("sdk"),candidate,max_warm_ratio=1.15)
