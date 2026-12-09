"""Local retention scoring API; only load trusted locally trained artifacts."""
import json
import math
from pathlib import Path
from contextlib import asynccontextmanager
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from churn_platform.inference import predict_churn
from churn_platform.explanations import explain_rows
from churn_platform.release import verify_release, verify_model_evidence
from churn_platform.contracts import Customer, Batch

def create_app(model_path="best_churn_model.pkl", decision_path="decision_results.json",
               evaluation_path="evaluation_results.json", manifest_path="release_manifest.json"):
    @asynccontextmanager
    async def lifespan(app):
        # Fail closed BEFORE deserializing trusted-local joblib model bytes.
        app.state.release = verify_release(
            model_path=model_path, decision_path=decision_path,
            evaluation_path=evaluation_path, manifest_path=manifest_path
        )
        app.state.model = joblib.load(model_path)
        app.state.score_verification_error = verify_model_evidence(
            app.state.model, json.loads(Path(evaluation_path).read_text())
        )
        report = json.loads(Path(decision_path).read_text())
        if report["methodology"]["holdout_used_for_selection"] is not False:
            raise ValueError("Invalid threshold provenance")
        threshold = float(report["development_threshold_selection"]["threshold"])
        if not math.isfinite(threshold) or not 0 < threshold <= 1:
            raise ValueError("Invalid threshold")
        app.state.threshold = threshold
        yield

    app = FastAPI(title="Customer retention API", version="0.9.0", lifespan=lifespan)
    def score(customers):
        frame = pd.DataFrame([c.model_dump(exclude={"customerID"}) for c in customers])
        predictions = predict_churn(frame, app.state.model, threshold=app.state.threshold)
        return [{"customerID": c.customerID, "churn_probability": float(p),
                 "above_threshold": bool(y)} for c, p, y in zip(customers, predictions.churn_probability, predictions.churn_prediction)]

    @app.get("/health")
    def health():
        return {"status": "ready", "threshold": app.state.threshold}

    @app.post("/predict")
    def predict(customer: Customer):
        return score([customer])[0]

    @app.post("/explain")
    def explain(customer: Customer):
        """Same fitted risk score, explained in additive model log-odds units."""
        frame = pd.DataFrame([customer.model_dump(exclude={"customerID"})])
        local = explain_rows(app.state.model, frame, top_n=6)[0]
        return {"customerID": customer.customerID,
                "above_threshold": local["churn_probability"] >= app.state.threshold,
                **local}

    @app.post("/predict/batch")
    def batch(request: Batch):
        results = score(request.customers)
        eligible = sorted((x for x in results if x["above_threshold"]),
                          key=lambda x: (-x["churn_probability"], x["customerID"]))
        selected = {x["customerID"] for x in eligible[:request.capacity]}
        for row in results:
            row["recommend_contact"] = row["customerID"] in selected
        return {"customers": results, "capacity": request.capacity,
                "recommended_contacts": len(selected), "threshold": app.state.threshold,
                "policy": "Risk ranking only; no estimated intervention effect"}
    return app

app = create_app()
