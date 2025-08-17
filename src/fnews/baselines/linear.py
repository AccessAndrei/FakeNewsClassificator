from dataclasses import dataclass
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score

@dataclass
class BaselineResult:
    name: str
    accuracy: float
    f1_macro: float
    f1_weighted: float

def make_logreg_pipeline(use_tfidf: bool = False, max_features: int = 50000) -> Pipeline:
    vec = (TfidfVectorizer if use_tfidf else CountVectorizer)(
        max_features=max_features,
        ngram_range=(1,2),
        lowercase=True
    )
    clf = LogisticRegression(max_iter=200, n_jobs=None)
    return Pipeline([("vec", vec), ("clf", clf)])

def run_baseline(name: str, X_train, y_train, X_test, y_test, use_tfidf: bool = False) -> BaselineResult:
    pipe = make_logreg_pipeline(use_tfidf=use_tfidf)
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)
    return BaselineResult(
        name=name,
        accuracy=float(accuracy_score(y_test, pred)),
        f1_macro=float(f1_score(y_test, pred, average="macro")),
        f1_weighted=float(f1_score(y_test, pred, average="weighted")),
    )
