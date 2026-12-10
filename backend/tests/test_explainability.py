import unittest
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'ml'))
from train_model import build_pipeline
from detector.ml.explainability import explain_prediction, warning_signs


class ExplainabilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = build_pipeline()
        cls.model.fit(['team meeting agenda', 'project schedule lunch', 'urgent verify password', 'urgent prize payment'], [0, 0, 1, 1])

    def test_contributions_reconstruct_decision(self):
        result = explain_prediction(self.model, 'urgent verify password', limit=100)
        scores = result['supports_scam'] + result['supports_legitimate']
        self.assertAlmostEqual(result['intercept'] + sum(x['contribution'] for x in scores), result['scam_log_odds'], places=5)
        self.assertTrue(result['supports_scam'])

    def test_unknown_words(self):
        result = explain_prediction(self.model, 'qzxqzx')
        self.assertEqual(result['recognized_features'], 0)
        self.assertEqual(result['supports_scam'], [])

    def test_rules_are_separate(self):
        self.assertTrue(warning_signs('Urgent: verify password.'))
        self.assertEqual(warning_signs('Team meeting on Monday'), [])


if __name__ == '__main__':
    unittest.main()
