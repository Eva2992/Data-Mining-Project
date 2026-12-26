# Online Shopping Churn — Decision Tree Workbench

Explore a CART decision-tree classifier for the online shopping churn dataset.
The browser workbench runs matching implementations in Python, Java, and C++,
and displays the learned tree, evaluation metrics, predictions, and dataset.

## Project structure

```text
Data-Mining-Project/
├── dataset/
│   └── online_shopping_churn_70.csv
├── server.py
├── web/
│   ├── index.html
│   ├── app.js
│   ├── style.css
│   └── assets/weka-j48-tree.png
└── models/
    ├── python/decision_tree.py
    ├── java/DecisionTree.java
    └── cpp/decision_tree.cpp
```

## Requirements and launch

Python 3.8+ is required for the local web server and Python model. Install the
Python model dependency with `pip install -r requirements.txt`. Java requires
a JDK (including `javac`); C++ requires g++ or clang++.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python server.py
```

Open <http://localhost:8000>. To use a non-default port, pass it to the server:

```bash
python3 server.py 9000
```

The interface reports when a language toolchain is unavailable. `JAVA_HOME`,
`JAVAC`, `JAVA`, and `CXX` can point to toolchains outside `PATH`.
This setup also detects a user-local JDK at
`~/.local/share/data-mining-project/jdk`, so Java can run without a system-wide
installation.

## Workbench features

- **Run Model:** first choose Python, Java, or C++; then set maximum tree depth,
  minimum samples to split, test-set ratio, and random seed, then run the model.
  Use the comparison dropdown to run the selected language and another available
  implementation and view their trees and evaluation metrics side by side.
- **Python / Colab match:** uses the four predictors Returned, Rating, Gender,
  and DeliveryDays with No/F encoded as 0 and Yes/M encoded as 1. Its displayed
  scikit-learn tree is fitted on all dataset rows with a default maximum depth
  of 3, matching the supplied figure;
  holdout metrics are computed separately from the train/test split.
- **Decision tree:** inspect the learned tree as a connected HTML/CSS diagram,
  including split conditions, class counts, and Gini impurity. Read the
  equivalent text rules alongside it.
- **Evaluation:** review accuracy, precision, recall, F1, training accuracy,
  false-positive rate, specificity, the confusion matrix, feature importance,
  and individual test predictions. R² is not used because this is a
  classification task.
- **Compare:** run every available implementation with the same parameter
  values. The Python Colab-compatible model uses four predictors; Java and C++
  retain their original full-feature CART models, so scores are not a
  same-feature language benchmark.
- **Compare with WEKA:** choose Python, Java, or C++ from the dropdown and render
  its freshly trained tree beside a WEKA J48 reference tree reconstructed from
  the supplied screenshot. The comparison also shows evaluation metrics for
  the selected implementation alongside estimated example WEKA metrics.
- **WEKA Tree:** view the supplied J48 tree screenshot and the clearly labeled
  estimated example metrics. The screenshot's leaf counts are training-tree
  counts, not a confusion matrix or test-set evaluation.
- **Predict Customer:** enter an order and request a churn prediction from
  either or both implementations.
- **Dataset:** view dataset statistics and search, paginate, or show all CSV
  rows. Empty cells are highlighted; numeric missing values are imputed with
  the median during model training.
- **Source Code:** inspect the Python, Java, and C++ model implementations.

## Run a model from the command line

All implementations accept the same options and emit a JSON result:

```bash
# Python
.venv/bin/python models/python/decision_tree.py --data dataset/online_shopping_churn_70.csv --max-depth 3

# Java
javac -d build/java models/java/DecisionTree.java
java -cp build/java DecisionTree --data dataset/online_shopping_churn_70.csv --max-depth 4

# C++
g++ -O2 -std=c++17 -o build/decision_tree_cpp models/cpp/decision_tree.cpp
./build/decision_tree_cpp --data dataset/online_shopping_churn_70.csv --max-depth 4
```

Options: `--max-depth N`, `--min-samples N`, `--test-ratio 0.2`, `--seed 42`,
and `--predict "Age,Gender,City,Category,Qty,UnitPrice,DiscountPct,Payment,DeliveryDays,Rating,Returned"`.
When `--data` is omitted, the models use
`dataset/online_shopping_churn_70.csv` relative to the project directory.

## Model method

1. **Target and features:** `Churned` (`Yes`/`No`) is the target. Python uses
   Returned, Rating, Gender, and DeliveryDays to match the Colab tree. Java
   and C++ use Age, Gender, City, Category, Qty, UnitPrice, DiscountPct,
   Payment, DeliveryDays, Rating, and Returned. OrderID, CustomerID, Product,
   and OrderDate are excluded from training.
2. **Missing values:** missing numeric values are filled with the column median.
3. **Train/test split:** a seeded portable shuffle gives both implementations
   the same train and test rows.
4. **Training:** Python uses scikit-learn's Gini CART implementation with
   numeric category encodings. Java and C++ use the original custom binary CART
   implementation with Gini impurity and categorical equality splits.
5. **Evaluation:** accuracy, precision, recall, F1, and the confusion matrix use
   `Yes` as the positive class. The false-positive rate is FP / (FP + TN), and
   specificity is TN / (TN + FP). Feature importance is based on weighted
   impurity decrease.
