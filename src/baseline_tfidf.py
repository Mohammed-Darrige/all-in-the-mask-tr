"""'Aks 1 Kill-Gate Baseline: Tuned Word+Char TF-IDF + LogisticRegression & LinearSVC."""

from __future__ import annotations

from typing import Sequence

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from src.data import StanceRecord
from src.prompts import format_cls_input
from src.train_eval import evaluate_predictions


def build_tfidf_pipeline(
    classifier_type: str = "logreg",
    c_value: float = 1.0,
    word_ngram_range: tuple[int, int] = (1, 2),
    char_ngram_range: tuple[int, int] = (3, 5),
    max_features_word: int = 25000,
    max_features_char: int = 35000,
) -> Pipeline:
    """Create a word + char_wb TF-IDF + balanced linear classifier pipeline."""
    features = FeatureUnion(
        [
            (
                "word",
                TfidfVectorizer(
                    ngram_range=word_ngram_range,
                    sublinear_tf=True,
                    max_features=max_features_word,
                ),
            ),
            (
                "char",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=char_ngram_range,
                    sublinear_tf=True,
                    max_features=max_features_char,
                ),
            ),
        ]
    )
    if classifier_type == "logreg":
        clf = LogisticRegression(
            C=c_value,
            max_iter=1500,
            class_weight="balanced",
            random_state=42,
        )
    elif classifier_type == "linearsvc":
        clf = LinearSVC(
            C=c_value,
            max_iter=3000,
            class_weight="balanced",
            random_state=42,
        )
    else:
        raise ValueError(f"Unsupported classifier_type: {classifier_type}")
    return Pipeline([("features", features), ("clf", clf)])


def run_tfidf_eval(
    train_records: Sequence[StanceRecord],
    val_records: Sequence[StanceRecord],
    test_records: Sequence[StanceRecord],
    labels: list[str],
    classifier_type: str = "logreg",
    c_grid: Sequence[float] = (0.1, 0.5, 1.0, 3.0, 10.0),
    use_target: bool = True,
    kill_gate_macro_f1: float = 0.85,
    word_ngram_range: tuple[int, int] = (1, 2),
    char_ngram_range: tuple[int, int] = (3, 5),
    max_features_word: int = 25000,
    max_features_char: int = 35000,
    cv_folds: list[dict[str, list[str]]] | None = None,
) -> dict:
    """Tune C strictly on val (or topic-grouped CV when provided), then evaluate on test."""
    label_to_id = {lbl: i for i, lbl in enumerate(labels)}

    def _to_text(rec: StanceRecord) -> str:
        return format_cls_input(rec) if use_target else rec.text

    x_train = [_to_text(r) for r in train_records]
    y_train = [label_to_id[r.label] for r in train_records]
    x_val = [_to_text(r) for r in val_records]
    y_val = [label_to_id[r.label] for r in val_records]
    x_test = [_to_text(r) for r in test_records]
    y_test = [label_to_id[r.label] for r in test_records]

    best_c = float(c_grid[0])
    best_sel_score = -1.0
    best_pipe: Pipeline | None = None

    if cv_folds is not None:
        pool_map = {r.id: r for r in list(train_records) + list(val_records)}
        for c_val in c_grid:
            fold_scores = []
            for fold in cv_folds:
                f_tr = [pool_map[rid] for rid in fold["train_ids"] if rid in pool_map]
                f_va = [pool_map[rid] for rid in fold["val_ids"] if rid in pool_map]
                if not f_tr or not f_va:
                    continue
                p = build_tfidf_pipeline(
                    classifier_type=classifier_type,
                    c_value=float(c_val),
                    word_ngram_range=word_ngram_range,
                    char_ngram_range=char_ngram_range,
                    max_features_word=max_features_word,
                    max_features_char=max_features_char,
                )
                p.fit([_to_text(r) for r in f_tr], [label_to_id[r.label] for r in f_tr])
                preds = p.predict([_to_text(r) for r in f_va]).tolist()
                m = evaluate_predictions([label_to_id[r.label] for r in f_va], preds, labels)
                fold_scores.append(m["macro_f1"])
            mean_score = sum(fold_scores) / max(len(fold_scores), 1)
            if mean_score > best_sel_score:
                best_sel_score = mean_score
                best_c = float(c_val)
        best_pipe = build_tfidf_pipeline(
            classifier_type=classifier_type,
            c_value=best_c,
            word_ngram_range=word_ngram_range,
            char_ngram_range=char_ngram_range,
            max_features_word=max_features_word,
            max_features_char=max_features_char,
        )
        best_pipe.fit(x_train, y_train)
    else:
        for c_val in c_grid:
            p = build_tfidf_pipeline(
                classifier_type=classifier_type,
                c_value=float(c_val),
                word_ngram_range=word_ngram_range,
                char_ngram_range=char_ngram_range,
                max_features_word=max_features_word,
                max_features_char=max_features_char,
            )
            p.fit(x_train, y_train)
            preds = p.predict(x_val).tolist()
            m = evaluate_predictions(y_val, preds, labels)
            if m["macro_f1"] > best_sel_score:
                best_sel_score = m["macro_f1"]
                best_c = float(c_val)
                best_pipe = p

    assert best_pipe is not None
    val_pred = best_pipe.predict(x_val).tolist()
    test_pred = best_pipe.predict(x_test).tolist()

    train_topics = {r.target for r in train_records if r.target}
    val_topics = [r.target for r in val_records] if any(r.target for r in val_records) else None
    test_topics = [r.target for r in test_records] if any(r.target for r in test_records) else None

    val_metrics = evaluate_predictions(y_val, val_pred, labels, topics=val_topics, train_topics=train_topics)
    test_metrics = evaluate_predictions(y_test, test_pred, labels, topics=test_topics, train_topics=train_topics)

    return {
        "classifier_type": classifier_type,
        "best_c": best_c,
        "selection_macro_f1": round(best_sel_score, 4),
        "use_target": use_target,
        "train_count": len(train_records),
        "val": val_metrics,
        "test": test_metrics,
        "test_preds": test_pred,
        "kill_gate_threshold": kill_gate_macro_f1,
        "kill_gate_passed": bool(test_metrics["macro_f1"] <= kill_gate_macro_f1),
    }
