# IN6227 – SVM vs KNN on Adult

## Overview
Compare SVM and KNN on the Adult Income dataset with a clean preprocessing pipeline (impute + scale + one-hot) and 5-fold CV.

## Run
```bash
python src/train_svm.py --train data/adult.data --test data/adult.test
python src/train_knn.py --train data/adult.data --test data/adult.test
python src/compare.py --svm outputs/svm_metrics.json --knn outputs/knn_metrics.json
```


## Result
| Model         | SVM | KNN |
|---------------| --- | --- |
| CV F1-macro   | 0.7896 | 0.7714|
| Train time(s) | 657.343 | 14.135 |
| TEST Accuracy | 0.8585 | 0.8407 |
| TEST ROC-AUC | 0.8932 | 0.8781 |
| TEST AP (PR AUC) | 0.7615 | 0.6867 |
| TEST Predict time(s) | 5.31420 | 1.89547|

