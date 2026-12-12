package screening;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.function.Supplier;

import org.junit.jupiter.api.Test;

/**
 * Unit tests for RandomForest, following Assignment 3, section 2.3 (RF-1 and RF-2).
 * To make the vote counts known in advance, each forest is built directly from fixed trees
 * (instead of being trained), using schema C and replacement values C of section 2.0.
 */
class RandomForestTest {

    private static final OutcomeLabel POS = OutcomeLabel.CANCER_POSITIVE;
    private static final OutcomeLabel NEG = OutcomeLabel.CANCER_NEGATIVE;

    // Feature indices of schema C.
    private static final int BMI = 0;
    private static final int AGE = 1;
    private static final int FAMILY_HISTORY = 2;
    private static final int TUMOR_SIZE = 3;

    // ----- Schema C and replacement values C (section 2.0) -----

    private static DatasetSchema schemaC() {
        Map<String, FeatureType> types = new LinkedHashMap<>();
        types.put("BMI", FeatureType.NON_BINARY_NUMERICAL);
        types.put("Age", FeatureType.NON_BINARY_NUMERICAL);
        types.put("Family_History", FeatureType.BINARY);
        types.put("Tumor_Size_cm", FeatureType.NON_BINARY_NUMERICAL);
        Map<String, double[]> bounds = new LinkedHashMap<>();
        bounds.put("BMI", new double[] {10, 80});
        bounds.put("Age", new double[] {0, 120});
        bounds.put("Tumor_Size_cm", new double[] {0, 20});
        return new DatasetSchema(
                List.of("BMI", "Age", "Family_History", "Tumor_Size_cm"),
                types,
                bounds,
                Map.of("Family_History", List.of("No", "Yes")),
                Map.of("Family_History", Map.of("No", 0, "Yes", 1)),
                "Patient_ID", "Cancer",
                Map.of("1", POS, "0", NEG));
    }

    private static final Map<String, String> REPLACEMENT_VALUES_C = Map.of(
            "BMI", "25.0", "Age", "50", "Family_History", "No", "Tumor_Size_cm", "1.5");

    // ----- Patient records (schema C) -----

    private static PatientRecord record(String id, String bmi) {
        Map<String, String> values = new LinkedHashMap<>();
        values.put("BMI", bmi);
        values.put("Age", "50");
        values.put("Family_History", "No");
        values.put("Tumor_Size_cm", "1.0");
        return new PatientRecord(id, values, null);
    }

    private static PatientRecord recordLow() {
        return record("100019", "25.0");
    }

    private static PatientRecord recordHigh() {
        return record("100020", "31.2");
    }

    private static PatientRecord recordMissing() {
        return record("100021", "");
    }

    private static PatientRecord recordSummary() {
        return record("100022", "27.0");
    }

    // ----- Trees ("yes" branch = left child) -----

    private static DecisionTree leafPos() {
        return new DecisionTree(POS);
    }

    private static DecisionTree leafNeg() {
        return new DecisionTree(NEG);
    }

    /** BMI <= 30.0: yes -> POS, no -> NEG. */
    private static DecisionTree treeBmi() {
        return new DecisionTree(BMI, 30.0, leafPos(), leafNeg());
    }

    /** BMI <= 30.0: yes -> NEG, no -> POS. */
    private static DecisionTree treeBmiReversed() {
        return new DecisionTree(BMI, 30.0, leafNeg(), leafPos());
    }

    /** Age <= 50.0: yes -> POS, no -> NEG. */
    private static DecisionTree treeAge() {
        return new DecisionTree(AGE, 50.0, leafPos(), leafNeg());
    }

    /** Family_History in {No}: yes -> POS, no -> NEG. */
    private static DecisionTree treeFamily() {
        return new DecisionTree(FAMILY_HISTORY, Set.of(0), leafPos(), leafNeg());
    }

    /** Tumor_Size_cm <= 2.0: yes -> POS, no -> NEG. */
    private static DecisionTree treeTumor() {
        return new DecisionTree(TUMOR_SIZE, 2.0, leafPos(), leafNeg());
    }

    /** BMI <= 30.0: yes -> (BMI <= 20.0: yes -> POS, no -> NEG), no -> NEG. */
    private static DecisionTree treeBmiTwice() {
        return new DecisionTree(BMI, 30.0, new DecisionTree(BMI, 20.0, leafPos(), leafNeg()), leafNeg());
    }

    /** BMI <= 30.0: yes -> (Age <= 50.0: yes -> POS, no -> NEG), no -> NEG. */
    private static DecisionTree treeBmiThenAge() {
        return new DecisionTree(BMI, 30.0, new DecisionTree(AGE, 50.0, leafPos(), leafNeg()), leafNeg());
    }

    // ----- Forests (99 trees each) -----

    /** Builds a forest from groups of (tree, number of copies). */
    @SafeVarargs
    private static RandomForest forest(Map.Entry<Supplier<DecisionTree>, Integer>... groups) {
        List<DecisionTree> trees = new ArrayList<>();
        for (Map.Entry<Supplier<DecisionTree>, Integer> group : groups) {
            for (int i = 0; i < group.getValue(); i++) {
                trees.add(group.getKey().get());
            }
        }
        assertEquals(99, trees.size(), "every forest has 99 trees");
        return new RandomForest(schemaC(), trees, REPLACEMENT_VALUES_C);
    }

    private static Map.Entry<Supplier<DecisionTree>, Integer> copies(Supplier<DecisionTree> tree, int count) {
        return Map.entry(tree, count);
    }

    private static RandomForest forestSplit() {
        return forest(copies(RandomForestTest::treeBmi, 50), copies(RandomForestTest::treeBmiReversed, 49));
    }

    private static RandomForest forestFour() {
        return forest(copies(RandomForestTest::treeTumor, 30), copies(RandomForestTest::treeBmi, 25),
                copies(RandomForestTest::treeAge, 25), copies(RandomForestTest::treeFamily, 19));
    }

    private static RandomForest forestTwo() {
        return forest(copies(RandomForestTest::treeAge, 60), copies(RandomForestTest::treeBmi, 39));
    }

    private static RandomForest forestLeaves() {
        return forest(copies(RandomForestTest::leafPos, 99));
    }

    private static RandomForest forestRepeat() {
        return forest(copies(RandomForestTest::treeBmiTwice, 99));
    }

    private static RandomForest forestImpute() {
        return forest(copies(RandomForestTest::treeTumor, 30), copies(RandomForestTest::treeBmiThenAge, 25),
                copies(RandomForestTest::treeAge, 25), copies(RandomForestTest::treeFamily, 19));
    }

    // ----- Assertion helpers -----

    private static void assertPrediction(PredictionResult result, OutcomeLabel expectedClass,
                                         int positiveVotes, int negativeVotes) {
        assertEquals(expectedClass, result.getPredictedClass());
        assertEquals(positiveVotes, result.getVoteCounts().get(POS), "positive votes");
        assertEquals(negativeVotes, result.getVoteCounts().get(NEG), "negative votes");
    }

    private static void assertEntry(CheckedFeature entry, String featureName, int treeCount) {
        assertEquals(featureName, entry.featureName);
        assertEquals(treeCount, entry.treeCount, featureName + " tree count");
    }

    // ----- RF-1: RandomForest::predict -----

    @Test
    void rf1a_exactlyAtThresholdIsPositive() {
        assertPrediction(forestSplit().predict(recordLow()), POS, 50, 49);
    }

    @Test
    void rf1b_oneVoteBelowThresholdIsNegative() {
        assertPrediction(forestSplit().predict(recordHigh()), NEG, 49, 50);
    }

    @Test
    void rf1c_missingValueUsesReplacementValue() {
        PatientRecord recordMissing = recordMissing();

        PredictionResult result = forestSplit().predict(recordMissing);

        assertPrediction(result, POS, 50, 49);
        assertFalse(recordMissing.hasValue("BMI"), "the record still has no BMI value");
    }

    // ----- RF-2: RandomForest::summarizeDecision -----

    @Test
    void rf2a_onlyTopThreeWithTieInSchemaOrder() {
        RandomForest forestFour = forestFour();
        PredictionResult resultFour = forestFour.predict(recordSummary());

        List<CheckedFeature> summary = forestFour.summarizeDecision(resultFour);

        assertEquals(3, summary.size());
        assertEntry(summary.get(0), "Tumor_Size_cm", 30);
        assertEntry(summary.get(1), "BMI", 25);
        assertEntry(summary.get(2), "Age", 25);
    }

    @Test
    void rf2b_fewerThanThreeCheckedFeatures() {
        RandomForest forestTwo = forestTwo();
        PredictionResult resultTwo = forestTwo.predict(recordSummary());

        List<CheckedFeature> summary = forestTwo.summarizeDecision(resultTwo);

        assertEquals(2, summary.size());
        assertEntry(summary.get(0), "Age", 60);
        assertEntry(summary.get(1), "BMI", 39);
    }

    @Test
    void rf2c_noTreeChecksAnyFeature() {
        RandomForest forestLeaves = forestLeaves();
        PredictionResult resultLeaves = forestLeaves.predict(recordSummary());

        assertTrue(forestLeaves.summarizeDecision(resultLeaves).isEmpty());
    }

    @Test
    void rf2d_featureCheckedTwiceCountsTreeOnce() {
        RandomForest forestRepeat = forestRepeat();
        PredictionResult resultRepeat = forestRepeat.predict(recordSummary());

        List<CheckedFeature> summary = forestRepeat.summarizeDecision(resultRepeat);

        assertEquals(1, summary.size());
        assertEntry(summary.get(0), "BMI", 99);
    }

    @Test
    void rf2e_missingValueFollowsReplacementAndIsReported() {
        RandomForest forestImpute = forestImpute();
        PatientRecord recordMissing = recordMissing();
        PredictionResult resultMissing = forestImpute.predict(recordMissing);

        List<CheckedFeature> summary = forestImpute.summarizeDecision(resultMissing);

        assertEquals(3, summary.size());
        assertEntry(summary.get(0), "Age", 50);
        assertEntry(summary.get(1), "Tumor_Size_cm", 30);
        assertEntry(summary.get(2), "BMI", 25);
        assertNull(summary.get(2).originalValue, "the BMI entry has no original value");
        assertEquals("25.0", summary.get(2).replacementValue);
        assertFalse(recordMissing.hasValue("BMI"), "the record still has no BMI value");
    }

    @Test
    void rf2f_resultFromDifferentModelIsRefused() {
        PredictionResult resultFour = forestFour().predict(recordSummary());
        RandomForest forestTwo = forestTwo();

        assertThrows(IllegalStateException.class, () -> forestTwo.summarizeDecision(resultFour));
    }
}
