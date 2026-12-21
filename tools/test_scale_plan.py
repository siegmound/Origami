"""Offline regression tests for capacity estimates, without model weights."""
import json
from pathlib import Path
import unittest

from scale_plan import MODELS, check_metadata, config_fields, plan


class ScaleTest(unittest.TestCase):
    def test_existing_archive(self):
        path = Path(__file__).resolve().parents[1] / "results/primary/size.json"
        receipt = json.loads(path.read_bytes())
        expected = receipt["category_bytes"].copy()
        expected.pop("padding_and_index")
        self.assertEqual(plan(7)["category_bytes"], expected)

    def test_geometry(self):
        for size, matrices, blocks, kv in [
            (7, 198, 118_988_800, 112),
            (14, 338, 230_768_640, 384),
            (32, 450, 511_918_080, 512),
            (72, 562, 1_136_001_024, 640),
        ]:
            with self.subTest(size=size):
                p = plan(size)
                self.assertEqual(p["matrices"], matrices)
                self.assertEqual(p["blocks"], blocks)
                self.assertEqual(p["kv_fp32_bytes_at_1024"], kv * 2**20)
                self.assertEqual(p["bf16_bytes"], p["parameters"] * 2)
                self.assertEqual(p["supported_by_v6"], size == 7)
                self.assertEqual(p["policy_a_rounding_extra_bytes"], 16 if size == 72 else 0)
                self.assertEqual(p["partial_tag_rows"], 80 * 8192 if size == 72 else 0)

    def test_72b_tag_boundaries(self):
        p = plan(72)
        # 462 blocks in each down_proj row need 116 bytes, with two tags unused.
        self.assertEqual(p["category_bytes"]["tags"], p["blocks"] // 4 + 80 * 8192 // 2)

    def test_reject_7b_normalization_on_larger_models(self):
        for size in (14, 32, 72):
            config = config_fields(MODELS[size])
            config["rms_norm_eps"] = 1e-6
            with self.assertRaisesRegex(ValueError, "rms_norm_eps"):
                check_metadata(size, config, {})

    def test_incomplete_index(self):
        model = MODELS[32]
        index = {"metadata": {"total_size": model.bf16_bytes}, "weight_map": {}}
        with self.assertRaisesRegex(ValueError, "shard"):
            check_metadata(32, config_fields(model), index)


if __name__ == "__main__":
    unittest.main()
