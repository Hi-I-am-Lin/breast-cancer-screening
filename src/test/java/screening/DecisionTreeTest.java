package screening;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Set;

import org.junit.jupiter.api.Test;

/**
 * Unit tests for DecisionTree, following Assignment 3, section 2.4 (DT-1 to DT-5).
 * The trees, vectors and records are those of section 2.4; the schema is schema D of section 2.0.
 */
class DecisionTreeTest {

    private static final double TOLERANCE = 1e-9;

    private static final OutcomeLabel POS = OutcomeLabel.CANCER_POSITIVE;
    private static final OutcomeLabel NEG = OutcomeLabel.CANCER_NEGATIVE;

    /** Schema D (tree): BMI (0), Age (1). */
    private static DatasetSchema schemaD() {
        return new DatasetSchema(
                List.of("BMI", "Age"),
                Map.of("BMI", FeatureType.NON_BINARY_NUMERICAL, "Age", FeatureType.NON_BINARY_NUMERICAL),
                Map.of("BMI", new double[] {10, 80}, "Age", new double[] {0, 120}),
                Map.of(),
                Map.of(),
                "Patient_ID", "Cancer",
                Map.of("1", POS, "0", NEG));
    }

    // ----- Trees for DT-2 to DT-4 -----

    private static DecisionTree leafPos() {
        return new DecisionTree(POS);
    }

    private static DecisionTree leafNeg() {
        return new DecisionTree(NEG);
    }

    /** BMI <= 30.0: yes -> POS, no -> NEG. */
    private static DecisionTree tree1Level() {
        return new DecisionTree(0, 30.0, leafPos(), leafNeg());
    }

    /** BMI <= 30.0: yes -> (Age <= 50.0: yes -> POS, no -> NEG), no -> NEG. */
    private static DecisionTree tree2Level() {
        DecisionTree ageCheck = new DecisionTree(1, 50.0, leafPos(), leafNeg());
        return new DecisionTree(0, 30.0, ageCheck, leafNeg());
    }

    // ----- Processed vectors (schema D: [BMI, Age]) -----

    private static final List<Double> VEC_BELOW_THRESHOLD = List.of(25.0, 60.0);
    private static final List<Double> VEC_AT_THRESHOLD = List.of(30.0, 60.0);
    private static final List<Double> VEC_ABOVE_THRESHOLD = List.of(30.1, 60.0);
    private static final List<Double> VEC_TWO_LEVEL_LEFT_POS = List.of(25.0, 45.0);
    private static final List<Double> VEC_TWO_LEVEL_RIGHT_NEG = List.of(25.0, 60.0);
    private static final List<Double> VEC_TWO_LEVEL_SHORTCUT = List.of(30.1, 45.0);

    // ----- Tree-growing records (schema D): {BMI, Age, Cancer} -----

    private static final double[][] GROWING_RECORDS = {
            {20, 55, 0}, // r1  100024
            {22, 35, 0}, // r2  100025
            {24, 60, 0}, // r3  100026
            {26, 45, 0}, // r4  100027
            {28, 30, 1}, // r5  100028
            {30, 65, 1}, // r6  100029
            {32, 40, 1}, // r7  100030
            {34, 50, 1}, // r8  100031
            {25, 40, 1}, // r9  100034
            {25, 40, 1}, // r10 100035
            {25, 40, 0}, // r11 100036
    };

    /** Processed vectors of records r(from+1) to r(to). */
    private static List<List<Double>> rows(int from, int to) {
        List<List<Double>> rows = new ArrayList<>();
        for (int i = from; i < to; i++) {
            rows.add(List.of(GROWING_RECORDS[i][0], GROWING_RECORDS[i][1]));
        }
        return rows;
    }

    /** Cancer labels of records r(from+1) to r(to). */
    private static List<OutcomeLabel> labels(int from, int to) {
        List<OutcomeLabel> labels = new ArrayList<>();
        for (int i = from; i < to; i++) {
            labels.add(GROWING_RECORDS[i][2] == 1 ? POS : NEG);
        }
        return labels;
    }

    private static List<OutcomeLabel> labelsOf(int... values) {
        List<OutcomeLabel> labels = new ArrayList<>();
        for (int value : values) {
            labels.add(value == 1 ? POS : NEG);
        }
        return labels;
    }

    // ----- DT-1: DecisionTree::gini -----

    @Test
    void dt1a_singleClass() {
        assertEquals(0.0, leafPos().gini(labelsOf(0, 0, 0, 0)), TOLERANCE);
    }

    @Test
    void dt1b_equallyFrequentClasses() {
        assertEquals(0.5, leafPos().gini(labelsOf(0, 0, 1, 1)), TOLERANCE);
    }

    @Test
    void dt1c_unequalMix() {
        assertEquals(0.48, leafPos().gini(labelsOf(0, 0, 0, 1, 1)), TOLERANCE);
    }

    // ----- DT-2: classify and getCheckedFeatures on a single leaf -----

    @Test
    void dt2a_positiveLeaf() {
        DecisionTree tree = leafPos();
        assertEquals(POS, tree.classify(VEC_BELOW_THRESHOLD));
        assertEquals(Set.of(), tree.getCheckedFeatures(VEC_BELOW_THRESHOLD));
    }

    @Test
    void dt2b_negativeLeaf() {
        DecisionTree tree = leafNeg();
        assertEquals(NEG, tree.classify(VEC_ABOVE_THRESHOLD));
        assertEquals(Set.of(), tree.getCheckedFeatures(VEC_ABOVE_THRESHOLD));
    }

    // ----- DT-3: classify and getCheckedFeatures around the threshold -----

    @Test
    void dt3_splitThreshold() {
        DecisionTree tree = tree1Level();

        assertEquals(POS, tree.classify(VEC_BELOW_THRESHOLD));
        assertEquals(Set.of(0), tree.getCheckedFeatures(VEC_BELOW_THRESHOLD));

        assertEquals(POS, tree.classify(VEC_AT_THRESHOLD));
        assertEquals(Set.of(0), tree.getCheckedFeatures(VEC_AT_THRESHOLD));

        assertEquals(NEG, tree.classify(VEC_ABOVE_THRESHOLD));
        assertEquals(Set.of(0), tree.getCheckedFeatures(VEC_ABOVE_THRESHOLD));
    }

    // ----- DT-4: path accumulation in a two-level tree -----

    @Test
    void dt4a_bothConditionsToPositive() {
        DecisionTree tree = tree2Level();
        assertEquals(POS, tree.classify(VEC_TWO_LEVEL_LEFT_POS));
        assertEquals(Set.of(0, 1), tree.getCheckedFeatures(VEC_TWO_LEVEL_LEFT_POS));
    }

    @Test
    void dt4b_bothConditionsToNegative() {
        DecisionTree tree = tree2Level();
        assertEquals(NEG, tree.classify(VEC_TWO_LEVEL_RIGHT_NEG));
        assertEquals(Set.of(0, 1), tree.getCheckedFeatures(VEC_TWO_LEVEL_RIGHT_NEG));
    }

    @Test
    void dt4c_leavesAtRoot() {
        DecisionTree tree = tree2Level();
        assertEquals(NEG, tree.classify(VEC_TWO_LEVEL_SHORTCUT));
        assertEquals(Set.of(0), tree.getCheckedFeatures(VEC_TWO_LEVEL_SHORTCUT));
    }

    // ----- DT-5: DecisionTree::grow -----

    @Test
    void dt5a_separableRecords() {
        List<List<Double>> rows = rows(0, 8);
        List<OutcomeLabel> labels = labels(0, 8);
        DecisionTree tree = new DecisionTree(POS);

        tree.grow(rows, labels, schemaD(), 2);

        assertFalse(tree.isLeaf());
        for (int i = 0; i < rows.size(); i++) {
            assertEquals(labels.get(i), tree.classify(rows.get(i)), "r" + (i + 1));
        }
    }

    @Test
    void dt5b_allSameLabel() {
        List<List<Double>> rows = rows(0, 4);
        DecisionTree tree = new DecisionTree(POS);

        tree.grow(rows, labels(0, 4), schemaD(), 2);

        assertTrue(tree.isLeaf());
        assertEquals(NEG, tree.classify(rows.get(0)));
    }

    @Test
    void dt5c_identicalValuesUseMajority() {
        List<List<Double>> rows = rows(8, 11);
        DecisionTree tree = new DecisionTree(NEG);

        tree.grow(rows, labels(8, 11), schemaD(), 2);

        assertTrue(tree.isLeaf());
        assertEquals(POS, tree.classify(rows.get(0)));
    }
}
