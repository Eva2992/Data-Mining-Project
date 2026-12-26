import java.io.*;
import java.nio.charset.StandardCharsets;
import java.nio.file.*;
import java.util.*;

/**
 * CART Decision Tree (Gini impurity) for the Online Shopping Churn dataset.
 * Same algorithm as the Python version (identical results).
 *
 * Compile: javac -d build DecisionTree.java
 * Run:     java -cp build DecisionTree --data dataset/online_shopping_churn_70.csv
 *              [--max-depth 4] [--min-samples 2] [--test-ratio 0.2] [--seed 42]
 *              [--predict "24,F,Dhaka,Electronics,1,22000,5,bKash,3,5,No"]
 */
public class DecisionTree {
    static final String[] FEATURES = {"Age", "Gender", "City", "Category", "Qty", "UnitPrice",
            "DiscountPct", "Payment", "DeliveryDays", "Rating", "Returned"};
    static final Set<String> NUMERIC = new HashSet<>(Arrays.asList(
            "Age", "Qty", "UnitPrice", "DiscountPct", "DeliveryDays", "Rating"));
    static final String TARGET = "Churned", POSITIVE = "Yes";

    /** A feature value: numeric or categorical. */
    static class Val {
        double num; String cat;
        Val(double n) { num = n; }
        Val(String c) { cat = c; }
    }

    static class Node {
        boolean leaf, numeric;
        int samples, c0, c1, feature = -1;
        double gini, threshold;
        String value, label;
        Node left, right;
    }

    static List<Val[]> X = new ArrayList<>();
    static List<Integer> y = new ArrayList<>();
    static List<String> ids = new ArrayList<>();
    static double[] importance = new double[FEATURES.length];
    static int maxDepth, minSamples;
    static double[] medians = new double[FEATURES.length];
    static StringBuilder imputedJson = new StringBuilder();
    static { Arrays.fill(medians, Double.NaN); }

    static boolean isNum(int f) { return NUMERIC.contains(FEATURES[f]); }

    static Val[] parseRow(String[] values) {
        Val[] row = new Val[FEATURES.length];
        for (int f = 0; f < FEATURES.length; f++)
            if (!isNum(f)) row[f] = new Val(values[f].trim());
            else if (values[f].trim().isEmpty()) row[f] = new Val(medians[f]);  // NaN while loading
            else row[f] = new Val(Double.parseDouble(values[f].trim()));
        return row;
    }

    static void loadCsv(String path) throws IOException {
        List<String> lines = new ArrayList<>();
        for (String ln : Files.readAllLines(Paths.get(path), StandardCharsets.UTF_8)) {
            ln = ln.replace("\r", "");
            if (!ln.trim().isEmpty()) lines.add(ln);
        }
        String[] header = lines.get(0).split(",");
        Map<String, Integer> idx = new HashMap<>();
        for (int i = 0; i < header.length; i++) idx.put(header[i], i);
        for (int k = 1; k < lines.size(); k++) {
            String[] cols = lines.get(k).split(",", -1);
            String[] vals = new String[FEATURES.length];
            for (int f = 0; f < FEATURES.length; f++) vals[f] = cols[idx.get(FEATURES[f])];
            X.add(parseRow(vals));
            y.add(cols[idx.get(TARGET)].equals(POSITIVE) ? 1 : 0);
            ids.add(cols[idx.get("OrderID")]);
        }
        // Preprocessing: impute missing numeric values with the column median.
        for (int f = 0; f < FEATURES.length; f++) {
            if (!isNum(f)) continue;
            List<Double> vals = new ArrayList<>();
            for (Val[] row : X) if (!Double.isNaN(row[f].num)) vals.add(row[f].num);
            Collections.sort(vals);
            int m = vals.size();
            medians[f] = m % 2 == 1 ? vals.get(m / 2) : (vals.get(m / 2 - 1) + vals.get(m / 2)) / 2.0;
            int missing = 0;
            for (Val[] row : X) if (Double.isNaN(row[f].num)) { row[f].num = medians[f]; missing++; }
            if (missing > 0) {
                if (imputedJson.length() > 0) imputedJson.append(',');
                imputedJson.append(q(FEATURES[f])).append(":{\"missing\":").append(missing)
                           .append(",\"median\":").append(d(medians[f])).append('}');
            }
        }
    }

    static int[] shuffleIndices(int n, long seed) {
        int[] idx = new int[n];
        for (int i = 0; i < n; i++) idx[i] = i;
        long state = seed;
        for (int i = n - 1; i > 0; i--) {
            state = (state * 1103515245L + 12345L) % 2147483648L;
            int j = (int) (state % (i + 1));
            int t = idx[i]; idx[i] = idx[j]; idx[j] = t;
        }
        return idx;
    }

    static double gini(int c0, int c1) {
        int n = c0 + c1;
        if (n == 0) return 0.0;
        double p0 = (double) c0 / n, p1 = (double) c1 / n;
        return 1.0 - p0 * p0 - p1 * p1;
    }

    static boolean goLeft(Val v, int f, double t, String c) {
        return isNum(f) ? v.num <= t : v.cat.equals(c);
    }

    static Node build(List<Integer> rows, int depth) {
        int n = rows.size(), c1 = 0;
        for (int r : rows) c1 += y.get(r);
        int c0 = n - c1;
        Node node = new Node();
        node.samples = n; node.c0 = c0; node.c1 = c1; node.gini = gini(c0, c1);
        node.label = c1 > c0 ? POSITIVE : "No";
        if (depth >= maxDepth || n < minSamples || c0 == 0 || c1 == 0) { node.leaf = true; return node; }

        double parent = node.gini, bestGain = 0.0, bestT = 0;
        int bestF = -1; String bestC = null;
        for (int f = 0; f < FEATURES.length; f++) {
            boolean num = isNum(f);
            TreeSet<Double> nums = new TreeSet<>();
            TreeSet<String> cats = new TreeSet<>();
            for (int r : rows) { if (num) nums.add(X.get(r)[f].num); else cats.add(X.get(r)[f].cat); }
            List<Double> thr = new ArrayList<>();
            List<String> cv = new ArrayList<>();
            if (num) {
                Double[] v = nums.toArray(new Double[0]);
                for (int k = 0; k + 1 < v.length; k++) thr.add((v[k] + v[k + 1]) / 2.0);
            } else cv.addAll(cats);
            int m = num ? thr.size() : cv.size();
            for (int k = 0; k < m; k++) {
                double t = num ? thr.get(k) : 0; String c = num ? null : cv.get(k);
                int l0 = 0, l1 = 0;
                for (int r : rows) if (goLeft(X.get(r)[f], f, t, c)) { if (y.get(r) == 1) l1++; else l0++; }
                int nl = l0 + l1, nr = n - nl;
                if (nl == 0 || nr == 0) continue;
                double gain = parent - ((double) nl / n) * gini(l0, l1) - ((double) nr / n) * gini(c0 - l0, c1 - l1);
                if (gain > bestGain + 1e-12) { bestGain = gain; bestF = f; bestT = t; bestC = c; }
            }
        }
        if (bestF < 0) { node.leaf = true; return node; }
        List<Integer> left = new ArrayList<>(), right = new ArrayList<>();
        for (int r : rows) (goLeft(X.get(r)[bestF], bestF, bestT, bestC) ? left : right).add(r);
        importance[bestF] += bestGain * n;
        node.feature = bestF; node.numeric = isNum(bestF); node.threshold = bestT; node.value = bestC;
        node.left = build(left, depth + 1);
        node.right = build(right, depth + 1);
        return node;
    }

    static String predict(Node node, Val[] x) {
        while (!node.leaf)
            node = goLeft(x[node.feature], node.feature, node.threshold, node.value) ? node.left : node.right;
        return node.label;
    }

    static int depthOf(Node n) { return n.leaf ? 0 : 1 + Math.max(depthOf(n.left), depthOf(n.right)); }
    static int leaves(Node n) { return n.leaf ? 1 : leaves(n.left) + leaves(n.right); }

    // ------------------------------------------------------------ JSON ----
    static String q(String s) { return s == null ? "null" : "\"" + s.replace("\\", "\\\\").replace("\"", "\\\"") + "\""; }
    static String d(double v) { return Double.toString(v); }

    static void treeJson(Node n, StringBuilder sb) {
        sb.append("{\"samples\":").append(n.samples).append(",\"counts\":[").append(n.c0).append(',').append(n.c1)
          .append("],\"gini\":").append(d(n.gini)).append(",\"label\":").append(q(n.label))
          .append(",\"leaf\":").append(n.leaf);
        if (!n.leaf) {
            sb.append(",\"feature\":").append(q(FEATURES[n.feature])).append(",\"numeric\":").append(n.numeric)
              .append(",\"threshold\":").append(n.numeric ? d(n.threshold) : "null")
              .append(",\"value\":").append(n.numeric ? "null" : q(n.value))
              .append(",\"left\":");
            treeJson(n.left, sb);
            sb.append(",\"right\":");
            treeJson(n.right, sb);
        }
        sb.append('}');
    }

    public static void main(String[] argv) throws IOException {
        Map<String, String> a = new HashMap<>();
        a.put("--data", "dataset/online_shopping_churn_70.csv"); a.put("--max-depth", "4");
        a.put("--min-samples", "2"); a.put("--test-ratio", "0.2"); a.put("--seed", "42");
        for (int i = 0; i + 1 < argv.length; i += 2) a.put(argv[i], argv[i + 1]);
        maxDepth = Integer.parseInt(a.get("--max-depth"));
        minSamples = Integer.parseInt(a.get("--min-samples"));
        double testRatio = Double.parseDouble(a.get("--test-ratio"));
        long seed = Long.parseLong(a.get("--seed"));

        long start = System.nanoTime();
        loadCsv(a.get("--data"));
        int[] order = shuffleIndices(X.size(), seed);
        int nTest = (int) (X.size() * testRatio + 0.5);
        List<Integer> test = new ArrayList<>(), train = new ArrayList<>();
        for (int i = 0; i < order.length; i++) (i < nTest ? test : train).add(order[i]);

        Node tree = build(train, 0);

        int trainCorrect = 0;
        for (int r : train) if (predict(tree, X.get(r)).equals(POSITIVE) == (y.get(r) == 1)) trainCorrect++;
        int tp = 0, fp = 0, tn = 0, fn = 0;
        StringBuilder preds = new StringBuilder("[");
        for (int k = 0; k < test.size(); k++) {
            int r = test.get(k);
            String p = predict(tree, X.get(r));
            boolean pos = p.equals(POSITIVE), act = y.get(r) == 1;
            if (pos && act) tp++; else if (pos) fp++; else if (act) fn++; else tn++;
            if (k > 0) preds.append(',');
            preds.append("{\"order_id\":").append(q(ids.get(r))).append(",\"actual\":").append(q(act ? POSITIVE : "No"))
                 .append(",\"predicted\":").append(q(p)).append('}');
        }
        preds.append(']');
        double acc = test.isEmpty() ? 0 : (double) (tp + tn) / test.size();
        double prec = tp + fp > 0 ? (double) tp / (tp + fp) : 0;
        double rec = tp + fn > 0 ? (double) tp / (tp + fn) : 0;
        double f1 = prec + rec > 0 ? 2 * prec * rec / (prec + rec) : 0;
        double totalImp = 0;
        for (double v : importance) totalImp += v;
        String custom = null;
        if (a.get("--predict") != null) custom = predict(tree, parseRow(a.get("--predict").split(",", -1)));
        double elapsed = (System.nanoTime() - start) / 1e6;

        StringBuilder sb = new StringBuilder();
        sb.append("{\"language\":\"Java\",\"params\":{\"max_depth\":").append(maxDepth)
          .append(",\"min_samples\":").append(minSamples).append(",\"test_ratio\":").append(d(testRatio))
          .append(",\"seed\":").append(seed).append("},\"imputed\":{").append(imputedJson)
          .append("},\"train_size\":").append(train.size())
          .append(",\"test_size\":").append(test.size())
          .append(",\"train_accuracy\":").append(d(train.isEmpty() ? 0 : (double) trainCorrect / train.size()))
          .append(",\"metrics\":{\"accuracy\":").append(d(acc)).append(",\"precision\":").append(d(prec))
          .append(",\"recall\":").append(d(rec)).append(",\"f1\":").append(d(f1))
          .append("},\"confusion\":{\"tp\":").append(tp).append(",\"fp\":").append(fp)
          .append(",\"tn\":").append(tn).append(",\"fn\":").append(fn).append("},\"feature_importance\":{");
        for (int f = 0; f < FEATURES.length; f++) {
            if (f > 0) sb.append(',');
            sb.append(q(FEATURES[f])).append(':').append(d(totalImp > 0 ? importance[f] / totalImp : 0));
        }
        sb.append("},\"tree_depth\":").append(depthOf(tree)).append(",\"leaves\":").append(leaves(tree))
          .append(",\"predictions\":").append(preds).append(",\"custom_prediction\":").append(q(custom))
          .append(",\"elapsed_ms\":").append(d(elapsed)).append(",\"tree\":");
        treeJson(tree, sb);
        sb.append('}');
        System.out.println(sb);
    }
}
