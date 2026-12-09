import unittest
from churn_platform.api import Customer, Batch
from pydantic import ValidationError

def example():
    return dict(customerID="A", gender="Female", SeniorCitizen=0, Partner="No",
        Dependents="No", tenure=0, PhoneService="No", MultipleLines="No phone service",
        InternetService="No", OnlineSecurity="No internet service", OnlineBackup="No internet service",
        DeviceProtection="No internet service", TechSupport="No internet service",
        StreamingTV="No internet service", StreamingMovies="No internet service",
        Contract="Month-to-month", PaperlessBilling="Yes", PaymentMethod="Mailed check",
        MonthlyCharges=20, TotalCharges=None)

class ApiTests(unittest.TestCase):
    def test_valid_zero_tenure(self):
        self.assertIsNone(Customer(**example()).TotalCharges)
    def test_invalid_input(self):
        for changes in ({"tenure":1}, {"MonthlyCharges":-1}, {"Churn":"Yes"}, {"OnlineSecurity":"Yes"}):
            with self.assertRaises(ValidationError):
                Customer(**(example() | changes))
    def test_duplicate_and_capacity(self):
        c=Customer(**example())
        for customers, capacity in (([c,c],1),([c],2)):
            with self.assertRaises(ValidationError):
                Batch(customers=customers, capacity=capacity)
