import unittest
import pandas as pd
from Customer_Churn_Prediction import ChurnFeatures

class FeatureTests(unittest.TestCase):
    def test_zero_tenure_and_inactive_services(self):
        row = dict(tenure=0, MonthlyCharges=20, TotalCharges=" ",
                   SeniorCitizen=0, PhoneService="No", MultipleLines="No phone service",
                   InternetService="No")
        for name in ["OnlineSecurity", "OnlineBackup", "DeviceProtection",
                     "TechSupport", "StreamingTV", "StreamingMovies"]:
            row[name] = "No internet service"
        frame = pd.DataFrame([row])
        result = ChurnFeatures().fit(frame).transform(frame)
        self.assertEqual(result.ServiceCount.iloc[0], 0)
        self.assertEqual(result.TotalCharges_log.iloc[0], 0)
        self.assertEqual(result.TenureSegment.iloc[0], "New")
        self.assertTrue(pd.isna(result.SpendingRatio.iloc[0]))

    def test_thresholds_are_frozen(self):
        train = pd.DataFrame({"MonthlyCharges": [20, 40], "tenure": [10, 20]})
        transformer = ChurnFeatures().fit(train)
        self.assertEqual(transformer.charge_median_, 30)
        self.assertEqual(transformer.tenure_median_, 15)

if __name__ == "__main__":
    unittest.main()
