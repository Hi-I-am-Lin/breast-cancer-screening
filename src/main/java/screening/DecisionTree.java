package screening;

import java.io.Serializable;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.Deque;
import java.util.HashSet;
import java.util.List;
import java.util.Random;
import java.util.Set;
import java.util.TreeMap;

/**
 * A node of a decision tree. Internal nodes and leaves use this same recursive class:
 * a leaf has a predicted label; an internal node has a split and two children.
 *
 * Training (SR-F1-T step 5):
 *  - At each split, randomly select featuresPerSplit features. If none of them can separate the
 *    records, the remaining features are tried; the node becomes a leaf only if no feature can.
 *  - A non-binary numerical feature is split as "value <= threshold", where the candidate
 *    thresholds are the midpoints between its consecutive distinct values in the node.
 *  - A binary or categorical feature is split by sending a subset of its categories to the left.
 *  - The split with the lowest weighted Gini impurity is chosen.
 *  - A node stops splitting when all its records have the same label or no split can separate
 *    them. The leaf outputs the majority label; a tie is broken at random.
 *
 * The tree keeps only its structure, not the training records.
 */
public class DecisionTree implements Serializable {

    private static final long serialVersionUID = 1L;

    /** Source of randomness for feature selection and tie-breaking. */
    private static final Random RANDOM = new Random();

    private int splitFeatureIndex;
    private double threshold;
    /** Encoded categories that go to the left branch; null for a numerical split. */
    private Set<Integer> splitCategories;
    private DecisionTree leftChild;
    private DecisionTree rightChild;
    /** Output of a leaf; null for an internal node. */
    private OutcomeLabel predictedLabel;

    /** Creates an internal node that splits a numerical feature: value <= threshold goes left. */
    public DecisionTree(int splitFeatureIndex, double threshold, DecisionTree leftChild, DecisionTree rightChild) {
        setNumericalSplit(splitFeatureIndex, threshold, leftChild, rightChild);
    }

    /** Creates an internal node that splits a binary or categorical feature by category subset. */
    public DecisionTree(int splitFeatureIndex, Set<Integer> splitCategories,
                        DecisionTree leftChild, DecisionTree rightChild) {
        setCategorySplit(splitFeatureIndex, splitCategories, leftChild, rightChild);
    }

    /** Creates a leaf that outputs predictedLabel. */
    public DecisionTree(OutcomeLabel predictedLabel) {
        setLeaf(predictedLabel);
    }

    /**
     * Grows a tree from this node using the given encoded records and their labels.
     * This node is replaced by the root of the new tree.
     *
     * @param rows             encoded records; each row follows schema.featureOrder
     * @param labels           the outcome label of each row
     * @param schema           gives the type of each feature
     * @param featuresPerSplit number of randomly selected features considered at each split
     */
    public void grow(List<List<Double>> rows, List<OutcomeLabel> labels, DatasetSchema schema, int featuresPerSplit) {
        if (rows.isEmpty() || rows.size() != labels.size()) {
            throw new IllegalArgumentException("A tree needs at least one record and one label per record.");
        }
        if (featuresPerSplit < 1) {
            throw new IllegalArgumentException("featuresPerSplit must be at least 1.");
        }
        double[][] x = toArray(rows);
        OutcomeLabel[] y = labels.toArray(new OutcomeLabel[0]);
        int featureCount = schema.featureOrder.size();

        // Grow node by node with an explicit stack, so that a deep tree cannot overflow the call stack.
        Deque<Object[]> pending = new ArrayDeque<>();
        int[] all = new int[x.length];
        Arrays.setAll(all, i -> i);
        pending.push(new Object[] {this, all});

        while (!pending.isEmpty()) {
            Object[] item = pending.pop();
            DecisionTree node = (DecisionTree) item[0];
            int[] nodeIndices = (int[]) item[1];

            Split split = isPure(y, nodeIndices) ? null : chooseSplit(x, y, nodeIndices, featureCount, featuresPerSplit, schema);
            if (split == null) {
                node.setLeaf(majorityLabel(y, nodeIndices));
                continue;
            }

            int[][] parts = partition(x, nodeIndices, split);
            DecisionTree left = new DecisionTree(OutcomeLabel.CANCER_NEGATIVE);
            DecisionTree right = new DecisionTree(OutcomeLabel.CANCER_NEGATIVE);
            if (split.categories == null) {
                node.setNumericalSplit(split.featureIndex, split.threshold, left, right);
            } else {
                node.setCategorySplit(split.featureIndex, split.categories, left, right);
            }
            pending.push(new Object[] {right, parts[1]});
            pending.push(new Object[] {left, parts[0]});
        }
    }

    /**
     * Finds the split with the lowest weighted Gini impurity among the given features.
     *
     * @param rows          encoded records
     * @param labels        the outcome label of each row
     * @param nodeIndices   indices of the rows that reach this node
     * @param featureSubset indices of the features to consider
     * @param schema        gives the type of each feature
     * @return the best split, or null if none of the features can separate the records
     */
    public Split findBestSplit(List<List<Double>> rows, List<OutcomeLabel> labels, List<Integer> nodeIndices,
                               List<Integer> featureSubset, DatasetSchema schema) {
        int[] indices = nodeIndices.stream().mapToInt(Integer::intValue).toArray();
        return findBestSplit(toArray(rows), labels.toArray(new OutcomeLabel[0]), indices, featureSubset, schema);
    }

    /**
     * Gini impurity 1 - sum(p_k^2) of a group of labels; 0 when all labels are the same.
     */
    public double gini(List<OutcomeLabel> labels) {
        int positive = 0;
        for (OutcomeLabel label : labels) {
            if (label == OutcomeLabel.CANCER_POSITIVE) {
                positive++;
            }
        }
        return gini(positive, labels.size() - positive);
    }

    public boolean isLeaf() {
        return predictedLabel != null;
    }

    /**
     * Follows an encoded record from this node to a leaf and returns the leaf's label.
     */
    public OutcomeLabel classify(List<Double> vector) {
        DecisionTree node = this;
        while (!node.isLeaf()) {
            node = node.goesLeft(vector.get(node.splitFeatureIndex)) ? node.leftChild : node.rightChild;
        }
        return node.predictedLabel;
    }

    /**
     * Follows an encoded record from this node to a leaf and returns the indices of the features
     * checked at the decision steps on that path (SR-F2 step 3). A feature checked more than once
     * appears once; a single leaf checks no feature.
     */
    public Set<Integer> getCheckedFeatures(List<Double> vector) {
        Set<Integer> checked = new HashSet<>();
        DecisionTree node = this;
        while (!node.isLeaf()) {
            checked.add(node.splitFeatureIndex);
            node = node.goesLeft(vector.get(node.splitFeatureIndex)) ? node.leftChild : node.rightChild;
        }
        return checked;
    }

    // ----- Node setters -----

    private void setNumericalSplit(int featureIndex, double threshold, DecisionTree left, DecisionTree right) {
        this.splitFeatureIndex = featureIndex;
        this.threshold = threshold;
        this.splitCategories = null;
        this.leftChild = left;
        this.rightChild = right;
        this.predictedLabel = null;
    }

    private void setCategorySplit(int featureIndex, Set<Integer> categories, DecisionTree left, DecisionTree right) {
        this.splitFeatureIndex = featureIndex;
        this.threshold = 0;
        this.splitCategories = Set.copyOf(categories);
        this.leftChild = left;
        this.rightChild = right;
        this.predictedLabel = null;
    }

    private void setLeaf(OutcomeLabel label) {
        this.splitFeatureIndex = -1;
        this.threshold = 0;
        this.splitCategories = null;
        this.leftChild = null;
        this.rightChild = null;
        this.predictedLabel = label;
    }

    private boolean goesLeft(double value) {
        if (splitCategories != null) {
            return splitCategories.contains((int) Math.round(value));
        }
        return value <= threshold;
    }

    // ----- Training helpers -----

    /**
     * Tries featuresPerSplit randomly selected features first; if none can separate the records,
     * tries the remaining features. Returns null if no feature can separate them.
     */
    private Split chooseSplit(double[][] x, OutcomeLabel[] y, int[] nodeIndices, int featureCount,
                              int featuresPerSplit, DatasetSchema schema) {
        List<Integer> shuffled = new ArrayList<>(featureCount);
        for (int f = 0; f < featureCount; f++) {
            shuffled.add(f);
        }
        Collections.shuffle(shuffled, RANDOM);
        int k = Math.min(featuresPerSplit, featureCount);

        Split split = findBestSplit(x, y, nodeIndices, shuffled.subList(0, k), schema);
        if (split == null && k < featureCount) {
            split = findBestSplit(x, y, nodeIndices, shuffled.subList(k, featureCount), schema);
        }
        return split;
    }

    private Split findBestSplit(double[][] x, OutcomeLabel[] y, int[] nodeIndices,
                                List<Integer> featureSubset, DatasetSchema schema) {
        Split best = null;
        for (int feature : featureSubset) {
            FeatureType type = schema.featureTypes.get(schema.featureOrder.get(feature));
            Split candidate = (type == FeatureType.NON_BINARY_NUMERICAL)
                    ? bestNumericalSplit(x, y, nodeIndices, feature)
                    : bestCategorySplit(x, y, nodeIndices, feature);
            if (candidate != null && (best == null || candidate.weightedGini < best.weightedGini)) {
                best = candidate;
            }
        }
        return best;
    }

    /**
     * Sorts the node's records by the feature and evaluates "value <= midpoint" between each pair
     * of consecutive distinct values.
     */
    private Split bestNumericalSplit(double[][] x, OutcomeLabel[] y, int[] nodeIndices, int feature) {
        Integer[] sorted = new Integer[nodeIndices.length];
        for (int i = 0; i < nodeIndices.length; i++) {
            sorted[i] = nodeIndices[i];
        }
        Arrays.sort(sorted, (a, b) -> Double.compare(x[a][feature], x[b][feature]));

        int totalPositive = countPositive(y, nodeIndices);
        int total = nodeIndices.length;
        int leftPositive = 0;
        Split best = null;
        for (int i = 0; i < total - 1; i++) {
            if (y[sorted[i]] == OutcomeLabel.CANCER_POSITIVE) {
                leftPositive++;
            }
            double value = x[sorted[i]][feature];
            double next = x[sorted[i + 1]][feature];
            if (value == next) {
                continue; // a threshold must lie between two distinct values
            }
            int leftCount = i + 1;
            double weighted = weightedGini(leftPositive, leftCount - leftPositive,
                    totalPositive - leftPositive, (total - leftCount) - (totalPositive - leftPositive));
            if (best == null || weighted < best.weightedGini) {
                best = new Split(feature, (value + next) / 2.0, null, weighted);
            }
        }
        return best;
    }

    /**
     * Evaluates every way of sending a subset of the categories present in the node to the left.
     * A subset and its complement give the same split, so only subsets containing the first
     * present category are evaluated.
     */
    private Split bestCategorySplit(double[][] x, OutcomeLabel[] y, int[] nodeIndices, int feature) {
        TreeMap<Integer, int[]> counts = new TreeMap<>(); // category -> {positive, negative}
        for (int index : nodeIndices) {
            int category = (int) Math.round(x[index][feature]);
            int[] c = counts.computeIfAbsent(category, key -> new int[2]);
            c[y[index] == OutcomeLabel.CANCER_POSITIVE ? 0 : 1]++;
        }
        if (counts.size() < 2) {
            return null; // only one category present: this feature cannot separate the records
        }

        List<Integer> categories = new ArrayList<>(counts.keySet());
        int totalPositive = countPositive(y, nodeIndices);
        int totalNegative = nodeIndices.length - totalPositive;
        int others = categories.size() - 1;
        Split best = null;
        // Bit i of mask selects categories.get(i + 1); categories.get(0) is always on the left.
        for (int mask = 0; mask < (1 << others) - 1; mask++) {
            Set<Integer> left = new HashSet<>();
            left.add(categories.get(0));
            for (int i = 0; i < others; i++) {
                if ((mask & (1 << i)) != 0) {
                    left.add(categories.get(i + 1));
                }
            }
            int leftPositive = 0;
            int leftNegative = 0;
            for (int category : left) {
                leftPositive += counts.get(category)[0];
                leftNegative += counts.get(category)[1];
            }
            double weighted = weightedGini(leftPositive, leftNegative,
                    totalPositive - leftPositive, totalNegative - leftNegative);
            if (best == null || weighted < best.weightedGini) {
                best = new Split(feature, 0, left, weighted);
            }
        }
        return best;
    }

    private int[][] partition(double[][] x, int[] nodeIndices, Split split) {
        int[] left = new int[nodeIndices.length];
        int[] right = new int[nodeIndices.length];
        int l = 0;
        int r = 0;
        for (int index : nodeIndices) {
            double value = x[index][split.featureIndex];
            boolean goesLeft = (split.categories != null)
                    ? split.categories.contains((int) Math.round(value))
                    : value <= split.threshold;
            if (goesLeft) {
                left[l++] = index;
            } else {
                right[r++] = index;
            }
        }
        return new int[][] {Arrays.copyOf(left, l), Arrays.copyOf(right, r)};
    }

    private static boolean isPure(OutcomeLabel[] y, int[] nodeIndices) {
        for (int index : nodeIndices) {
            if (y[index] != y[nodeIndices[0]]) {
                return false;
            }
        }
        return true;
    }

    private static OutcomeLabel majorityLabel(OutcomeLabel[] y, int[] nodeIndices) {
        int positive = countPositive(y, nodeIndices);
        int negative = nodeIndices.length - positive;
        if (positive == negative) {
            return RANDOM.nextBoolean() ? OutcomeLabel.CANCER_POSITIVE : OutcomeLabel.CANCER_NEGATIVE;
        }
        return positive > negative ? OutcomeLabel.CANCER_POSITIVE : OutcomeLabel.CANCER_NEGATIVE;
    }

    private static int countPositive(OutcomeLabel[] y, int[] nodeIndices) {
        int positive = 0;
        for (int index : nodeIndices) {
            if (y[index] == OutcomeLabel.CANCER_POSITIVE) {
                positive++;
            }
        }
        return positive;
    }

    private static double gini(int positive, int negative) {
        int total = positive + negative;
        if (total == 0) {
            return 0.0;
        }
        double p = (double) positive / total;
        double q = (double) negative / total;
        return 1.0 - (p * p + q * q);
    }

    /** Weighted Gini impurity of the two parts of a split. */
    private static double weightedGini(int leftPositive, int leftNegative, int rightPositive, int rightNegative) {
        int leftCount = leftPositive + leftNegative;
        int rightCount = rightPositive + rightNegative;
        int total = leftCount + rightCount;
        return (leftCount * gini(leftPositive, leftNegative) + rightCount * gini(rightPositive, rightNegative)) / total;
    }

    private static double[][] toArray(List<List<Double>> rows) {
        double[][] x = new double[rows.size()][];
        for (int i = 0; i < rows.size(); i++) {
            List<Double> row = rows.get(i);
            x[i] = new double[row.size()];
            for (int j = 0; j < row.size(); j++) {
                x[i][j] = row.get(j);
            }
        }
        return x;
    }
}
