import unittest

from experiments.porous_bridge.src import porous_bridge as bridge


class SourceSplitTests(unittest.TestCase):
    def test_source_identity_split_is_complete_and_disjoint(self) -> None:
        config = bridge.BridgeConfig()
        train, validation, test = map(set, (config.train_ids, config.validation_ids, config.test_ids))
        self.assertFalse(train & validation)
        self.assertFalse(train & test)
        self.assertFalse(validation & test)
        self.assertEqual(train | validation | test, set(range(48)))

    def test_source_bank_replays_deterministically(self) -> None:
        config = bridge.BridgeConfig(source_count=2)
        first, _, _, _ = bridge.build_source_bank(config)
        second, _, _, _ = bridge.build_source_bank(config)
        for left, right in zip(first, second, strict=True):
            self.assertEqual(left["source_id"], right["source_id"])
            self.assertTrue((left["m_intact"] == right["m_intact"]).all())
