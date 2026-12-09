"""Exercise actual trained model via HTTP interface and reconcile holdout."""
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from churn_platform.api import app

raw=pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")
raw["TotalCharges"]=pd.to_numeric(raw["TotalCharges"],errors="coerce")
expected=pd.read_csv("retention_targeting.csv")
rows=raw.set_index("customerID").loc[expected.customerID].reset_index().drop(columns="Churn")
records=json.loads(rows.to_json(orient="records"))
times=[]
actual=[]
with TestClient(app) as client:
    assert client.get("/health").status_code==200
    for start in range(0,len(records),500):
        chunk=records[start:start+500]
        t=time.perf_counter()
        response=client.post("/predict/batch",json={"customers":chunk,"capacity":50})
        times.append(time.perf_counter()-t)
        assert response.status_code==200,response.text
        body=response.json()
        assert body["recommended_contacts"]<=50
        eligible=sorted((x for x in body["customers"] if x["above_threshold"]),key=lambda x:(-x["churn_probability"],x["customerID"]))
        assert {x["customerID"] for x in eligible[:50]}=={x["customerID"] for x in body["customers"] if x["recommend_contact"]}
        actual.extend(body["customers"])
    single=client.post("/predict",json=records[0])
    assert single.status_code==200,single.text
    np.testing.assert_allclose(single.json()["churn_probability"],expected.churn_probability.iloc[0])
    assert client.post("/predict",json=records[0]|{"Churn":"Yes"}).status_code==422
    assert client.post("/predict/batch",json={"customers":[records[0],records[0]],"capacity":1}).status_code==422
np.testing.assert_allclose([x["churn_probability"] for x in actual],expected.churn_probability,rtol=1e-10,atol=1e-12)
np.testing.assert_array_equal([x["above_threshold"] for x in actual],expected.churn_prediction)
assert [x["customerID"] for x in actual]==expected.customerID.tolist()
report={"holdout_records_verified":len(actual),"batch_requests":len(times),"batch_latency_seconds":times,"max_probability_error":float(np.max(np.abs(np.array([x["churn_probability"] for x in actual])-expected.churn_probability))),"benchmark_scope":"in-process HTTP test client, not network load test"}
Path("api_validation.json").write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
