"""Model candidates, hyperparameter search and fold-local preprocessing."""
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from churn_platform.features import ChurnFeatures
from churn_platform.config import NUMERIC_FEATURES, CATEGORICAL_FEATURES

def build_preprocessor():
    """Build a fresh, unfitted estimator for each training run."""
    return ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median", add_indicator=True)),
                          ("scaler", StandardScaler())]), NUMERIC_FEATURES),
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore"))]), CATEGORICAL_FEATURES)
    ])

def train_models(X_train, y_train, preprocessor):
    candidates = {
        "LogisticRegression": (LogisticRegression(max_iter=1000, random_state=42),
                               {"classifier__C": [0.1, 1, 10], "classifier__class_weight": [None, "balanced"]}),
        "RandomForest": (RandomForestClassifier(random_state=42, n_jobs=1),
                         {"classifier__max_depth": [5, 10, None], "classifier__class_weight": [None, "balanced"]}),
        "XGBoost": (XGBClassifier(eval_metric="aucpr", random_state=42, n_jobs=1),
                    {"classifier__max_depth": [3, 5], "classifier__learning_rate": [0.05, 0.1]})
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    searches = {}
    for name, (clf, grid) in candidates.items():
        pipe = Pipeline([("features", ChurnFeatures()), ("preprocessing", preprocessor),
                         ("classifier", clf)])
        search = GridSearchCV(pipe, grid, cv=cv, scoring="average_precision", n_jobs=-1,
                              error_score="raise")
        search.fit(X_train, y_train)
        searches[name] = search
    return searches

