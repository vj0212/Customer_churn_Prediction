"""Fast contract tests for the modularized package and legacy entrypoint."""
import unittest
import numpy as np
from Customer_Churn_Prediction import ChurnFeatures as LegacyFeatures
from churn_platform.features import ChurnFeatures
from churn_platform.modeling import build_preprocessor
from churn_platform.inference import predict_churn

class ModuleContractTests(unittest.TestCase):
    def test_compatibility_export(self):
        self.assertIs(LegacyFeatures, ChurnFeatures)

    def test_pipeline_has_correct_step_names(self):
        preprocessor = build_preprocessor()
        self.assertEqual([name for name, _, _ in preprocessor.transformers], ["num", "cat"])
        self.assertEqual([name for name, _ in preprocessor.transformers[0][1].steps], ["imputer", "scaler"])

    def test_prediction_accepts_single_raw_dict(self):
        class StubModel:
            def predict_proba(self, frame):
                return np.array([[0.2, 0.8]])
            def predict(self, frame):
                return [1]
        prediction = predict_churn({"tenure": 3}, model=StubModel())
        self.assertEqual(prediction.churn_prediction.iloc[0], 1)
        self.assertAlmostEqual(prediction.churn_probability.iloc[0], 0.8)

if __name__ == "__main__":
    unittest.main()
