package screening;

import java.io.Serializable;
import java.util.ArrayList;
import java.util.EnumMap;
import java.util.List;
import java.util.Map;
import java.util.UUID;

/**
 * A random forest classifier: decision trees grown on bootstrap samples, combined by voting.
 *
 * The forest keeps its trees and the preprocessing settings needed for prediction (schema and
 * missing-value replacement values), but never the training records. Each forest has its own
 * model identifier, which is stored with every prediction it makes.
 */
public class RandomForest implements Serializable {

    private static final long serialVersionUID = 1L;

    private final DatasetSchema schema;
    private final List<DecisionTree> trees;
    private final Map<String, String> replacementValues;
    private final String modelId;
    /** A record is classified as cancer-positive if at least this many trees vote for it (SR-F1-P step 4). */
    private final int positiveVoteThreshold = 50;
    /** Number of features shown in a decision summary (SR-F2). */
    private final int summaryLimit = 3;
    /** Number of randomly selected features considered at each split (SR-F1-T step 5). */
    private final int featuresPerSplit = 4;

    /**
     * Creates an empty forest; trees are added one at a time with addTree.
     *
     * @param replacementValues saved missing-value replacement of each feature, e.g. "25.0" or "No"
     */
    public RandomForest(DatasetSchema schema, Map<String, String> replacementValues) {
        this(schema, new ArrayList<>(), replacementValues);
    }

    /**
     * Creates a forest from existing trees.
     */
    public RandomForest(DatasetSchema schema, List<DecisionTree> trees, Map<String, String> replacementValues) {
        this.schema = schema;
        this.trees = new ArrayList<>(trees);
        this.replacementValues = Map.copyOf(replacementValues);
        this.modelId = UUID.randomUUID().toString();
    }

    /**
     * Grows one decision tree on an encoded bootstrap sample and adds it to the forest.
     * Only the tree is kept, not the sample (Figure C1).
     *
     * @param rows   encoded records of one bootstrap sample, without record identifiers
     * @param labels the outcome label of each row
     */
    public void addTree(List<List<Double>> rows, List<OutcomeLabel> labels) {
        DecisionTree tree = new DecisionTree(OutcomeLabel.CANCER_NEGATIVE);
        tree.grow(rows, labels, schema, featuresPerSplit);
        trees.add(tree);
    }

    public String getModelId() {
        return modelId;
    }

    /**
     * Classifies one patient record (SR-F1-P steps 1-5).
     *
     * @return the classification, vote counts and this forest's model identifier
     * @throws IllegalArgumentException with an explanatory message if the record is invalid
     *                                  or cannot be encoded with the saved settings
     */
    public PredictionResult predict(PatientRecord record) {
        String errorMessage = record.validate(schema);
        if (errorMessage != null) {
            throw new IllegalArgumentException(errorMessage);
        }
        List<Double> vector = record.encode(schema, replacementValues);
        Map<OutcomeLabel, Integer> voteCounts = getVotes(vector);
        OutcomeLabel predictedClass = voteCounts.get(OutcomeLabel.CANCER_POSITIVE) >= positiveVoteThreshold
                ? OutcomeLabel.CANCER_POSITIVE
                : OutcomeLabel.CANCER_NEGATIVE;
        return new PredictionResult(record, modelId, predictedClass, voteCounts);
    }

    /**
     * Classifies records in their original order (SR-F1-P step 6). An invalid record gets a
     * result holding its error message, and the remaining records are still classified.
     */
    public List<PredictionResult> predictBatch(List<PatientRecord> records) {
        List<PredictionResult> results = new ArrayList<>(records.size());
        for (PatientRecord record : records) {
            try {
                results.add(predict(record));
            } catch (IllegalArgumentException e) {
                results.add(new PredictionResult(record, e.getMessage()));
            }
        }
        return results;
    }

    /**
     * Lists up to three prediction features checked by the largest number of trees on the
     * selected record's decision paths, with the patient's original values (SR-F2).
     * Ties are resolved by the schema's feature order. The record, the result and this forest
     * are not changed; only an encoded copy of the record is used to trace the paths.
     *
     * @return the ranked features; empty if no tree checked any feature
     * @throws IllegalStateException if the result was not produced by this forest
     */
    public List<CheckedFeature> summarizeDecision(PredictionResult result) {
        if (!modelId.equals(result.getModelId())) {
            throw new IllegalStateException(
                    "The model has changed since this record was classified. Please classify the record again.");
        }
        PatientRecord record = result.getRecord();
        int[] treeCounts = countTreesCheckingFeatures(record.encode(schema, replacementValues));

        List<Integer> ranked = new ArrayList<>();
        for (int feature = 0; feature < treeCounts.length; feature++) {
            if (treeCounts[feature] > 0) {
                ranked.add(feature);
            }
        }
        // Highest count first; equal counts keep the schema's feature order (the sort is stable).
        ranked.sort((a, b) -> Integer.compare(treeCounts[b], treeCounts[a]));

        List<CheckedFeature> summary = new ArrayList<>();
        for (int feature : ranked.subList(0, Math.min(summaryLimit, ranked.size()))) {
            String name = schema.featureOrder.get(feature);
            String originalValue = record.getValue(name);
            String replacementValue = originalValue == null ? replacementValues.get(name) : null;
            summary.add(new CheckedFeature(name, originalValue, replacementValue, treeCounts[feature]));
        }
        return summary;
    }

    /**
     * For each feature, counts the trees whose decision path for the encoded record checked it
     * at least once (SR-F2 step 4).
     */
    private int[] countTreesCheckingFeatures(List<Double> vector) {
        int[] counts = new int[schema.featureOrder.size()];
        for (DecisionTree tree : trees) {
            for (int feature : tree.getCheckedFeatures(vector)) {
                counts[feature]++;
            }
        }
        return counts;
    }

    /**
     * Collects one vote from each tree and counts the votes for each class (SR-F1-P step 3).
     */
    private Map<OutcomeLabel, Integer> getVotes(List<Double> vector) {
        Map<OutcomeLabel, Integer> votes = new EnumMap<>(OutcomeLabel.class);
        votes.put(OutcomeLabel.CANCER_POSITIVE, 0);
        votes.put(OutcomeLabel.CANCER_NEGATIVE, 0);
        for (DecisionTree tree : trees) {
            votes.merge(tree.classify(vector), 1, Integer::sum);
        }
        return votes;
    }
}
