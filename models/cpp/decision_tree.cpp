// CART Decision Tree (Gini impurity) for the Online Shopping Churn dataset.
// Same algorithm as the Python and Java versions (identical results).
//
// Compile: g++ -O2 -std=c++17 -o decision_tree decision_tree.cpp
// Run:     ./decision_tree --data online_shopping_churn_70.csv
//              [--max-depth 4] [--min-samples 2] [--test-ratio 0.2] [--seed 42]
//              [--predict "24,F,Dhaka,Electronics,1,22000,5,bKash,3,5,No"]
#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <string>
#include <vector>

using namespace std;

static const vector<string> FEATURES = {"Age", "Gender", "City", "Category", "Qty", "UnitPrice",
                                        "DiscountPct", "Payment", "DeliveryDays", "Rating", "Returned"};
static const set<string> NUMERIC = {"Age", "Qty", "UnitPrice", "DiscountPct", "DeliveryDays", "Rating"};
static const string TARGET = "Churned", POSITIVE = "Yes";

struct Val { double num = 0; string cat; };
using Row = vector<Val>;

struct Node {
    bool leaf = false, numeric = false;
    int samples = 0, c0 = 0, c1 = 0, feature = -1;
    double gini = 0, threshold = 0;
    string value, label;
    unique_ptr<Node> left, right;
};

static vector<Row> X;
static vector<int> y;
static vector<string> ids;
static vector<double> importance(FEATURES.size(), 0.0);
static int maxDepth, minSamples;
static vector<double> medians(FEATURES.size(), NAN);
static string imputedJson;
static string q(const string& s);
static string d(double v);

static bool isNum(int f) { return NUMERIC.count(FEATURES[f]) > 0; }

static vector<string> split(const string& s, char d) {
    vector<string> out; string cur;
    for (char ch : s) { if (ch == d) { out.push_back(cur); cur.clear(); } else if (ch != '\r') cur += ch; }
    out.push_back(cur);
    return out;
}

static Row parseRow(const vector<string>& values) {
    Row row(FEATURES.size());
    for (size_t f = 0; f < FEATURES.size(); f++) {
        if (!isNum((int)f)) row[f].cat = values[f];
        else if (values[f].find_first_not_of(" \t") == string::npos) row[f].num = medians[f];  // NaN while loading
        else row[f].num = stod(values[f]);
    }
    return row;
}

static void loadCsv(const string& path) {
    ifstream in(path);
    if (!in) { cerr << "Cannot open " << path << endl; exit(1); }
    string line; vector<string> lines;
    while (getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.find_first_not_of(" \t") != string::npos) lines.push_back(line);
    }
    vector<string> header = split(lines[0], ',');
    map<string, int> idx;
    for (size_t i = 0; i < header.size(); i++) idx[header[i]] = (int)i;
    for (size_t k = 1; k < lines.size(); k++) {
        vector<string> cols = split(lines[k], ','), vals;
        for (const string& f : FEATURES) vals.push_back(cols[idx[f]]);
        X.push_back(parseRow(vals));
        y.push_back(cols[idx[TARGET]] == POSITIVE ? 1 : 0);
        ids.push_back(cols[idx["OrderID"]]);
    }
    // Preprocessing: impute missing numeric values with the column median.
    for (int f = 0; f < (int)FEATURES.size(); f++) {
        if (!isNum(f)) continue;
        vector<double> vals;
        for (const Row& row : X) if (!isnan(row[f].num)) vals.push_back(row[f].num);
        sort(vals.begin(), vals.end());
        size_t m = vals.size();
        medians[f] = m % 2 ? vals[m / 2] : (vals[m / 2 - 1] + vals[m / 2]) / 2.0;
        int missing = 0;
        for (Row& row : X) if (isnan(row[f].num)) { row[f].num = medians[f]; missing++; }
        if (missing) {
            if (!imputedJson.empty()) imputedJson += ',';
            imputedJson += q(FEATURES[f]) + ":{\"missing\":" + to_string(missing) + ",\"median\":" + d(medians[f]) + "}";
        }
    }
}

static vector<int> shuffleIndices(int n, long long seed) {
    vector<int> idx(n);
    for (int i = 0; i < n; i++) idx[i] = i;
    long long state = seed;
    for (int i = n - 1; i > 0; i--) {
        state = (state * 1103515245LL + 12345LL) % 2147483648LL;
        int j = (int)(state % (i + 1));
        swap(idx[i], idx[j]);
    }
    return idx;
}

static double gini(int c0, int c1) {
    int n = c0 + c1;
    if (n == 0) return 0.0;
    double p0 = (double)c0 / n, p1 = (double)c1 / n;
    return 1.0 - p0 * p0 - p1 * p1;
}

static bool goLeft(const Val& v, int f, double t, const string& c) {
    return isNum(f) ? v.num <= t : v.cat == c;
}

static unique_ptr<Node> build(const vector<int>& rows, int depth) {
    int n = (int)rows.size(), c1 = 0;
    for (int r : rows) c1 += y[r];
    int c0 = n - c1;
    auto node = make_unique<Node>();
    node->samples = n; node->c0 = c0; node->c1 = c1; node->gini = gini(c0, c1);
    node->label = c1 > c0 ? POSITIVE : "No";
    if (depth >= maxDepth || n < minSamples || c0 == 0 || c1 == 0) { node->leaf = true; return node; }

    double parent = node->gini, bestGain = 0.0, bestT = 0;
    int bestF = -1; string bestC;
    for (int f = 0; f < (int)FEATURES.size(); f++) {
        bool num = isNum(f);
        vector<double> thr; vector<string> cv;
        if (num) {
            set<double> s; for (int r : rows) s.insert(X[r][f].num);
            vector<double> v(s.begin(), s.end());
            for (size_t k = 0; k + 1 < v.size(); k++) thr.push_back((v[k] + v[k + 1]) / 2.0);
        } else {
            set<string> s; for (int r : rows) s.insert(X[r][f].cat);
            cv.assign(s.begin(), s.end());
        }
        size_t m = num ? thr.size() : cv.size();
        for (size_t k = 0; k < m; k++) {
            double t = num ? thr[k] : 0; string c = num ? "" : cv[k];
            int l0 = 0, l1 = 0;
            for (int r : rows) if (goLeft(X[r][f], f, t, c)) { if (y[r]) l1++; else l0++; }
            int nl = l0 + l1, nr = n - nl;
            if (nl == 0 || nr == 0) continue;
            double gain = parent - ((double)nl / n) * gini(l0, l1) - ((double)nr / n) * gini(c0 - l0, c1 - l1);
            if (gain > bestGain + 1e-12) { bestGain = gain; bestF = f; bestT = t; bestC = c; }
        }
    }
    if (bestF < 0) { node->leaf = true; return node; }
    vector<int> left, right;
    for (int r : rows) (goLeft(X[r][bestF], bestF, bestT, bestC) ? left : right).push_back(r);
    importance[bestF] += bestGain * n;
    node->feature = bestF; node->numeric = isNum(bestF); node->threshold = bestT; node->value = bestC;
    node->left = build(left, depth + 1);
    node->right = build(right, depth + 1);
    return node;
}

static string predict(const Node* node, const Row& x) {
    while (!node->leaf)
        node = goLeft(x[node->feature], node->feature, node->threshold, node->value) ? node->left.get() : node->right.get();
    return node->label;
}

static int depthOf(const Node* n) { return n->leaf ? 0 : 1 + max(depthOf(n->left.get()), depthOf(n->right.get())); }
static int leaves(const Node* n) { return n->leaf ? 1 : leaves(n->left.get()) + leaves(n->right.get()); }

// --------------------------------------------------------------- JSON ----
static string q(const string& s) {
    string o = "\"";
    for (char ch : s) { if (ch == '"' || ch == '\\') o += '\\'; o += ch; }
    return o + "\"";
}
static string d(double v) { char buf[64]; snprintf(buf, sizeof buf, "%.17g", v); return buf; }

static void treeJson(const Node* n, ostringstream& sb) {
    sb << "{\"samples\":" << n->samples << ",\"counts\":[" << n->c0 << ',' << n->c1 << "],\"gini\":" << d(n->gini)
       << ",\"label\":" << q(n->label) << ",\"leaf\":" << (n->leaf ? "true" : "false");
    if (!n->leaf) {
        sb << ",\"feature\":" << q(FEATURES[n->feature]) << ",\"numeric\":" << (n->numeric ? "true" : "false")
           << ",\"threshold\":" << (n->numeric ? d(n->threshold) : "null")
           << ",\"value\":" << (n->numeric ? "null" : q(n->value)) << ",\"left\":";
        treeJson(n->left.get(), sb);
        sb << ",\"right\":";
        treeJson(n->right.get(), sb);
    }
    sb << '}';
}

int main(int argc, char** argv) {
    map<string, string> a = {{"--data", "dataset/online_shopping_churn_70.csv"}, {"--max-depth", "4"},
                             {"--min-samples", "2"}, {"--test-ratio", "0.2"}, {"--seed", "42"}};
    for (int i = 1; i + 1 < argc; i += 2) a[argv[i]] = argv[i + 1];
    maxDepth = stoi(a["--max-depth"]);
    minSamples = stoi(a["--min-samples"]);
    double testRatio = stod(a["--test-ratio"]);
    long long seed = stoll(a["--seed"]);

    auto start = chrono::steady_clock::now();
    loadCsv(a["--data"]);
    vector<int> order = shuffleIndices((int)X.size(), seed);
    int nTest = (int)(X.size() * testRatio + 0.5);
    vector<int> test(order.begin(), order.begin() + nTest), train(order.begin() + nTest, order.end());

    unique_ptr<Node> tree = build(train, 0);

    int trainCorrect = 0;
    for (int r : train) if ((predict(tree.get(), X[r]) == POSITIVE) == (y[r] == 1)) trainCorrect++;
    int tp = 0, fp = 0, tn = 0, fn = 0;
    ostringstream preds; preds << '[';
    for (size_t k = 0; k < test.size(); k++) {
        int r = test[k];
        string p = predict(tree.get(), X[r]);
        bool pos = p == POSITIVE, act = y[r] == 1;
        if (pos && act) tp++; else if (pos) fp++; else if (act) fn++; else tn++;
        if (k) preds << ',';
        preds << "{\"order_id\":" << q(ids[r]) << ",\"actual\":" << q(act ? POSITIVE : "No")
              << ",\"predicted\":" << q(p) << '}';
    }
    preds << ']';
    double acc = test.empty() ? 0 : (double)(tp + tn) / test.size();
    double prec = tp + fp ? (double)tp / (tp + fp) : 0;
    double rec = tp + fn ? (double)tp / (tp + fn) : 0;
    double f1 = prec + rec > 0 ? 2 * prec * rec / (prec + rec) : 0;
    double totalImp = 0;
    for (double v : importance) totalImp += v;
    string custom = "null";
    if (a.count("--predict")) custom = q(predict(tree.get(), parseRow(split(a["--predict"], ','))));
    double elapsed = chrono::duration<double, milli>(chrono::steady_clock::now() - start).count();

    ostringstream sb;
    sb << "{\"language\":\"C++\",\"params\":{\"max_depth\":" << maxDepth << ",\"min_samples\":" << minSamples
       << ",\"test_ratio\":" << d(testRatio) << ",\"seed\":" << seed << "},\"imputed\":{" << imputedJson << "},\"train_size\":" << train.size()
       << ",\"test_size\":" << test.size()
       << ",\"train_accuracy\":" << d(train.empty() ? 0 : (double)trainCorrect / train.size())
       << ",\"metrics\":{\"accuracy\":" << d(acc) << ",\"precision\":" << d(prec) << ",\"recall\":" << d(rec)
       << ",\"f1\":" << d(f1) << "},\"confusion\":{\"tp\":" << tp << ",\"fp\":" << fp << ",\"tn\":" << tn
       << ",\"fn\":" << fn << "},\"feature_importance\":{";
    for (size_t f = 0; f < FEATURES.size(); f++) {
        if (f) sb << ',';
        sb << q(FEATURES[f]) << ':' << d(totalImp > 0 ? importance[f] / totalImp : 0);
    }
    sb << "},\"tree_depth\":" << depthOf(tree.get()) << ",\"leaves\":" << leaves(tree.get())
       << ",\"predictions\":" << preds.str() << ",\"custom_prediction\":" << custom
       << ",\"elapsed_ms\":" << d(elapsed) << ",\"tree\":";
    treeJson(tree.get(), sb);
    sb << '}';
    cout << sb.str() << endl;
    return 0;
}
