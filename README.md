# Customer Churn Intelligence | Who gets the next call?

A retention team can review only **141 of 1,409 customers**. Ranking by estimated risk puts **110 of the 374 historical churners** in those 141 places. That gives 78.01% precision and **2.94×** the holdout churn rate. It still leaves 264 historical churners outside the list.

[Technical guide](TECHNICAL_GUIDE.md) · [Results](docs/figures/metrics.json) · [SQL model](docs/mart_architecture.md) · [API](docs/api.md) · [Rebuild on main](.github/workflows/overview.yml) · [Full test suite](.github/workflows/validate.yml)

## How much does a bigger contact list buy?

| Share reviewed | Customers | Historical churners found | Precision | Share of all churners found |
| ---: | ---: | ---: | ---: | ---: |
| 5% | 71 | 61 | 85.92% | 16.31% |
| 10% | 141 | 110 | 78.01% | 29.41% |
| 20% | 282 | 191 | 67.73% | 51.07% |
| 30% | 423 | 248 | 58.63% | 66.31% |

Going from 10% to 20% adds 141 reviews and finds 81 more historical churners. The next 141 reviews find 57. A larger team can cover more churners, but each extra review becomes less productive.

![Lift at increasing contact capacities compared with ranking at random](docs/figures/top_k_lift.svg)

Run `python inspect_capacity.py` to recompute the table and the marginal yield from the saved counts. It uses only the Python standard library. No fitting or external services are required.

## Where the evidence comes from

- **Data.** The [Telco CSV](WA_Fn-UseC_-Telco-Customer-Churn.csv) has 7,043 customer snapshots. A [SQLite mart](churn_platform/mart.py) checks the customer grain. The model reads the same validated CSV directly.
- **Prediction.** Five-fold validation on 5,634 development rows selected logistic regression over the tested random forest and XGBoost configurations. Holdout average precision was **0.6652**. The data are cross-sectional, so the score measures retrospective ranking.
- **Decisions.** The [retention planner](docs/retention_decisions.md) includes a no-contact option. The [financial scenarios](docs/economics/interpretation.md) assume costs and offer effects. A separate [synthetic trial](docs/uplift/interpretation.md) demonstrates how to estimate incremental effects with treatment and control data. The historical snapshot cannot show who would stay because of a call.

## Reproduce the full workflow

Use a clean Python 3.11 environment at the repository root.

```bash
python -m pip install -r requirements.txt
churn-project --dry-run
churn-project
uvicorn churn_platform.api:app --host 127.0.0.1 --port 8000
```

Open the local API docs at `http://127.0.0.1:8000/docs`. Compare a prediction with its explanation and a call to `POST /retention/plan`. To reuse your own validated local model, run `churn-project --skip-training`. Optional MLflow tracking uses a separate environment with [requirements-tracking.txt](requirements-tracking.txt).

The [full guide](TECHNICAL_GUIDE.md) covers feature engineering, model selection, explanations, monitoring, release checks and how the experiments evolved. [Inspect the frozen benchmark](tests/fixtures/batch01_reference.json) or [check the documentation](tests/assert_readme.py) to trace the numbers.
