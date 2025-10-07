
import json, argparse, math, csv

def load_metrics(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def fmt_num(x, nd=4):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "NA"
    try:
        return f"{float(x):.{nd}f}"
    except Exception:
        return str(x)

def build_rows(svm, knn):
    return [
        ("Model",                 svm.get("model","SVM"),                 knn.get("model","KNN")),
        ("CV F1-macro",           fmt_num(svm.get("cv_f1_macro")),        fmt_num(knn.get("cv_f1_macro"))),
        ("Train time (s)",        fmt_num(svm.get("train_time_s"), 3),    fmt_num(knn.get("train_time_s"), 3)),
        ("TEST Accuracy",         fmt_num(svm["test"]["test_accuracy"]),  fmt_num(knn["test"]["test_accuracy"])),
        ("TEST F1-macro",         fmt_num(svm["test"]["test_f1_macro"]),  fmt_num(knn["test"]["test_f1_macro"])),
        ("TEST ROC-AUC",          fmt_num(svm["test"]["roc_auc"]),        fmt_num(knn["test"]["roc_auc"])),
        ("TEST AP (PR AUC)",      fmt_num(svm["test"]["avg_precision"]),  fmt_num(knn["test"]["avg_precision"])),
        ("TEST Predict time (s)", fmt_num(svm["test"]["predict_time_s"],5), fmt_num(knn["test"]["predict_time_s"],5)),
    ]

def print_table(rows):
    colw = [24, 16, 16]
    headers = ["Metric", "SVM", "KNN"]
    print(f"{headers[0]:<{colw[0]}} {headers[1]:>{colw[1]}} {headers[2]:>{colw[2]}}")
    print("-" * (sum(colw) + 2))
    for metric, v_svm, v_knn in rows:
        print(f"{metric:<{colw[0]}} {str(v_svm):>{colw[1]}} {str(v_knn):>{colw[2]}}")
    print("\nNotes: 'NA' 表示该指标不可用（如缺少 predict_proba）。")

def save_markdown(rows, out_path):
    lines = ["| Metric | SVM | KNN |", "|---|---:|---:|"]
    for m, s, k in rows:
        lines.append(f"| {m} | {s} | {k} |")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

def save_csv(rows, out_path):
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["Metric", "SVM", "KNN"])
        for r in rows:
            w.writerow(r)

def main():
    ap = argparse.ArgumentParser(description="Compare SVM and KNN metrics JSONs.")
    ap.add_argument("--svm", default="outputs/svm_metrics.json", help="Path to SVM metrics JSON")
    ap.add_argument("--knn", default="outputs/knn_metrics.json", help="Path to KNN metrics JSON")
    ap.add_argument("--out-md", default="", help="Optional path to write Markdown table")
    ap.add_argument("--out-csv", default="", help="Optional path to write CSV")
    args = ap.parse_args()

    svm = load_metrics(args.svm)
    knn = load_metrics(args.knn)
    rows = build_rows(svm, knn)

    print_table(rows)

    if args.out_md:
        save_markdown(rows, args.out_md)
        print(f"Markdown saved to: {args.out_md}")
    if args.out_csv:
        save_csv(rows, args.out_csv)
        print(f"CSV saved to: {args.out_csv}")

if __name__ == "__main__":
    main()
