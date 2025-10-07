
import argparse, time, json, numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score,
                             average_precision_score, classification_report)
from sklearn.neighbors import KNeighborsClassifier
import joblib


ADULT_COLUMNS = [
    "age","workclass","fnlwgt","education","education_num","marital_status",
    "occupation","relationship","race","sex","capital_gain","capital_loss",
    "hours_per_week","native_country","income"
]

def read_adult(train_path, test_path):
    """
    读取 adult.data / adult.test
    - 将 ? 视为缺失
    - adult.test 第一行是说明，需 skiprows=1
    - 去除字符串首尾空格与末尾句号（>50K. -> >50K）
    """
    df_train = pd.read_csv(train_path, names=ADULT_COLUMNS, na_values="?", skipinitialspace=True)
    df_test  = pd.read_csv(test_path,  names=ADULT_COLUMNS, na_values="?", skipinitialspace=True, skiprows=1)

    for df in (df_train, df_test):
        for c in df.columns:
            if df[c].dtype == object:
                df[c] = df[c].astype(str).str.strip().str.replace(r"\.$", "", regex=True)

    y_train = df_train["income"]
    y_test  = df_test["income"]
    X_train = df_train.drop(columns=["income"])
    X_test  = df_test.drop(columns=["income"])
    return X_train, y_train, X_test, y_test

def make_ohe():
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)

def build_preprocess(X):
    """
    构建预处理流水线：
    - 数值列：中位数填补 + 标准化
    - 类别列：众数填补 + OneHot（稠密输出，避免 KNN 报错）
    """
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()

    num_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler())
    ])
    cat_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("ohe", make_ohe())   # 关键：稠密输出
    ])

    preprocess = ColumnTransformer([
        ("num", num_pipe, num_cols),
        ("cat", cat_pipe, cat_cols)
    ])
    return preprocess

def evaluate(grid, X_test, y_test):
    """
    在测试集上评估：Accuracy、F1-macro、ROC-AUC、PR AUC、预测时长
    """
    t0 = time.time()
    y_pred = grid.predict(X_test)
    pred_time = time.time() - t0

    y_true_bin = (y_test == ">50K").astype(int)
    try:
        y_prob = grid.predict_proba(X_test)[:, 1]
        roc = roc_auc_score(y_true_bin, y_prob)
        ap  = average_precision_score(y_true_bin, y_prob)
    except Exception:
        roc, ap = float("nan"), float("nan")

    report = classification_report(y_test, y_pred, digits=4)
    metrics = {
        "test_accuracy": accuracy_score(y_test, y_pred),
        "test_f1_macro": f1_score(y_test, y_pred, average="macro"),
        "roc_auc": roc,
        "avg_precision": ap,
        "predict_time_s": pred_time,
        "classification_report": report
    }
    return metrics

def main():
    parser = argparse.ArgumentParser(description="Train & evaluate KNN on Adult dataset.")
    parser.add_argument("--train", default="data/adult.data", help="Path to adult.data")
    parser.add_argument("--test",  default="data/adult.test", help="Path to adult.test")
    parser.add_argument("--save_model", default="knn_best_model.joblib", help="Output model path. '' to skip")
    parser.add_argument("--save_metrics", default="knn_metrics.json", help="Output metrics JSON path. '' to skip")
    parser.add_argument("--jobs", type=int, default=-1, help="n_jobs for GridSearchCV")
    args = parser.parse_args()

    X_train, y_train, X_test, y_test = read_adult(args.train, args.test)

    preprocess = build_preprocess(X_train)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    pipe = Pipeline([
        ("prep", preprocess),
        ("clf", KNeighborsClassifier())
    ])
    param = {
        "clf__n_neighbors": [3, 5, 7, 9],
        "clf__weights": ["uniform", "distance"],
        "clf__p": [1, 2]  # 1=曼哈顿, 2=欧氏
    }

    t0 = time.time()
    grid = GridSearchCV(pipe, param, scoring="f1_macro", cv=cv, n_jobs=args.jobs, verbose=0)
    grid.fit(X_train, y_train)
    train_time = time.time() - t0

    test_metrics = evaluate(grid, X_test, y_test)

    summary = {
        "model": "KNN",
        "best_params": grid.best_params_,
        "cv_f1_macro": grid.best_score_,
        "train_time_s": train_time,
        "test": test_metrics
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))

    if args.save_model:
        joblib.dump(grid.best_estimator_, args.save_model)
        print(f"Saved KNN model to: {args.save_model}")
    if args.save_metrics:
        with open(args.save_metrics, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        print(f"Saved KNN metrics to: {args.save_metrics}")

if __name__ == "__main__":
    main()
