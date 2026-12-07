package screening;

import java.io.BufferedInputStream;
import java.io.BufferedOutputStream;
import java.io.File;
import java.io.IOException;
import java.io.ObjectInputStream;
import java.io.ObjectOutputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.AtomicMoveNotSupportedException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;

/**
 * Model component: the only class that reads and stores the full set of training records.
 * It validates and preprocesses the training data, and trains the random forest by passing it
 * one encoded bootstrap sample at a time (SR-F1-T, Figure C1).
 *
 * It trains and saves the model (SR-F1-T), loads the saved model (SR-F1-L), reads files of
 * patient records to classify (SR-F1-P), and retrieves similar training records (SR-F3).
 */
public class TrainingDataset {

    /** Number of decision trees in the forest (UR-N2, SR-F1-T step 4). */
    private final int treeCount = 99;
    /** Most similar training records shown by similar-case retrieval (SR-F3). */
    private final int similarCaseLimit = 10;
    /** Comparison feature used when the user selects none (SR-F3 step 1). */
    private final String defaultComparisonFeature = "BMI";
    /** Invalid records listed in the error message when training stops (the rest are counted). */
    private static final int MAX_LISTED_ERRORS = 5;
    /** Written first in the model file, to recognise a file saved by this program. */
    private static final String MODEL_FILE_FORMAT = "BreastCancerScreeningModel/1";

    private final DatasetSchema schema;
    private final Path modelFile;
    private final Random random = new Random();

    /** Validated training records before replacement and encoding, in their original order. */
    private volatile List<PatientRecord> records;
    private volatile RandomForest forest;

    public TrainingDataset(DatasetSchema schema, Path modelFile) {
        this.schema = schema;
        this.modelFile = modelFile;
    }

    /**
     * Trains a new random forest from a labeled training file (SR-F1-T steps 1-6).
     * The previous model, if any, is replaced only when training succeeds.
     *
     * @return a short summary of the records used, e.g. "8,000 records used."
     * @throws IllegalArgumentException with an explanatory message if training cannot be completed
     */
    public String train(File trainingFile) {
        List<PatientRecord> allRecords = readRecords(trainingFile, true);
        List<PatientRecord> validRecords = validateTrainingRecords(allRecords);
        Map<String, String> replacementValues = computeReplacementValues(validRecords);

        // Encode the records once; a bootstrap sample is then a list of row indices.
        List<List<Double>> rows = new ArrayList<>(validRecords.size());
        List<OutcomeLabel> labels = new ArrayList<>(validRecords.size());
        for (PatientRecord record : validRecords) {
            rows.add(record.encode(schema, replacementValues));
            labels.add(outcomeLabelOf(record));
        }

        RandomForest newForest = new RandomForest(schema, replacementValues);
        for (int t = 0; t < treeCount; t++) {
            List<Integer> sampleIndices = bootstrapSample(rows.size());
            List<List<Double>> sampleRows = new ArrayList<>(sampleIndices.size());
            List<OutcomeLabel> sampleLabels = new ArrayList<>(sampleIndices.size());
            for (int index : sampleIndices) {
                sampleRows.add(rows.get(index));
                sampleLabels.add(labels.get(index));
            }
            newForest.addTree(sampleRows, sampleLabels);
        }

        // Training succeeded: keep the new forest and the validated records, replacing any previous model.
        this.records = List.copyOf(validRecords);
        this.forest = newForest;

        // SR-F1-T step 7: save to the model file. If saving fails, the model stays available for this session.
        try {
            saveModel();
        } catch (IOException | RuntimeException e) {
            throw new IllegalStateException(String.format(
                    "Training completed (%,d records used), but the model could not be saved.", validRecords.size()), e);
        }

        int excluded = allRecords.size() - validRecords.size();
        String summary = String.format("%,d records used", validRecords.size());
        return excluded == 0
                ? summary + "."
                : summary + String.format(" (%,d excluded for missing or invalid outcome labels).", excluded);
    }

    public boolean hasTrainedModel() {
        return forest != null;
    }

    /** Returns the trained forest, or null if no model has been trained or loaded. */
    public RandomForest getForest() {
        return forest;
    }

    /**
     * Checks whether a saved model file exists (SR-F1-L step 1).
     */
    public boolean hasSavedModel() {
        return Files.isRegularFile(modelFile);
    }

    /**
     * Reads the trained forest, preprocessing settings and training records from the model file
     * and makes them available without retraining; the forest keeps its original model
     * identifier (SR-F1-L steps 3-5).
     *
     * @throws IllegalStateException if the file cannot be read, or its prediction features do not
     *                               match the current dataset schema; no trained model is then kept
     */
    public void loadSavedModel() {
        try (ObjectInputStream in = new ObjectInputStream(
                new BufferedInputStream(Files.newInputStream(modelFile)))) {
            if (!MODEL_FILE_FORMAT.equals(in.readObject())) {
                throw new IllegalStateException("The file is not a saved screening model.");
            }
            DatasetSchema savedSchema = (DatasetSchema) in.readObject();
            RandomForest savedForest = (RandomForest) in.readObject();
            List<?> savedRecords = (List<?>) in.readObject();
            if (!sameFeatures(savedSchema, schema)) {
                throw new IllegalStateException("The saved model's prediction features do not match the current schema.");
            }
            List<PatientRecord> loadedRecords = new ArrayList<>(savedRecords.size());
            for (Object record : savedRecords) {
                loadedRecords.add((PatientRecord) record);
            }
            this.records = List.copyOf(loadedRecords);
            this.forest = savedForest;
        } catch (IOException | ClassNotFoundException | ClassCastException | IllegalStateException e) {
            this.records = null;
            this.forest = null;
            throw new IllegalStateException("The saved model could not be loaded: " + e.getMessage(), e);
        }
    }

    /**
     * Finds the training records most similar to the selected patient record (SR-F3).
     * Comparison features default to BMI and must be prediction features. Each eligible training
     * record is scored by the mean difference over the usable comparison features: for a
     * non-binary numerical feature the absolute difference divided by the feature's training
     * range, for a binary or categorical feature 0 if the values match and 1 otherwise.
     * Records are ranked by increasing score, ties in their original training order.
     * Neither the selected record nor the training records are changed.
     *
     * @param featureNames comparison features chosen by the user; empty for the default
     * @return up to ten similar cases and the features used
     * @throws IllegalArgumentException with an explanatory message if retrieval cannot proceed
     */
    public SimilarCaseResult findSimilarCases(PatientRecord record, List<String> featureNames) {
        List<PatientRecord> trainingRecords = records;
        if (trainingRecords == null) {
            throw new IllegalStateException("No training records are loaded.");
        }

        // Step 1: the comparison features, in the schema's feature order.
        List<String> requested = (featureNames == null || featureNames.isEmpty())
                ? List.of(defaultComparisonFeature) : featureNames;
        for (String feature : requested) {
            if (!schema.featureOrder.contains(feature)) {
                throw new IllegalArgumentException(feature + " is not a prediction feature and cannot be used for comparison.");
            }
        }
        List<String> features = new ArrayList<>();
        for (String feature : schema.featureOrder) {
            if (requested.contains(feature)) {
                features.add(feature);
            }
        }

        // Step 2: the selected record must have every comparison value; eligible training records too.
        List<String> missing = new ArrayList<>();
        for (String feature : features) {
            if (!record.hasValue(feature)) {
                missing.add(feature);
            }
        }
        if (!missing.isEmpty()) {
            throw new IllegalArgumentException("The selected record has no value for " + String.join(", ", missing)
                    + (missing.size() == 1 ? ", which is needed for comparison." : ", which are needed for comparison."));
        }
        String selectedId = record.getRecordId();
        List<PatientRecord> eligible = new ArrayList<>();
        for (PatientRecord candidate : trainingRecords) {
            boolean isSelectedRecord = selectedId != null && !selectedId.isBlank() && selectedId.equals(candidate.getRecordId());
            if (!isSelectedRecord && outcomeLabelOf(candidate) != null && features.stream().allMatch(candidate::hasValue)) {
                eligible.add(candidate);
            }
        }
        if (eligible.isEmpty()) {
            throw new IllegalArgumentException("No training records with complete comparison values are available");
        }

        // Step 3: drop numerical features whose training range is zero.
        List<String> usable = new ArrayList<>();
        Map<String, Double> ranges = new HashMap<>();
        for (String feature : features) {
            if (schema.featureTypes.get(feature) == FeatureType.NON_BINARY_NUMERICAL) {
                double range = rangeOf(feature);
                if (range == 0) {
                    continue;
                }
                ranges.put(feature, range);
            }
            usable.add(feature);
        }
        if (usable.isEmpty()) {
            throw new IllegalArgumentException("Similarity cannot be calculated because no usable comparison features remain");
        }

        // Steps 4-6: score every eligible record and rank them; List.sort is stable, so ties keep the original order.
        List<SimilarCase> scored = new ArrayList<>(eligible.size());
        for (PatientRecord candidate : eligible) {
            double total = 0;
            for (String feature : usable) {
                total += featureDifference(feature, record.getValue(feature), candidate.getValue(feature),
                        ranges.getOrDefault(feature, 0.0));
            }
            scored.add(new SimilarCase(candidate, total / usable.size()));
        }
        scored.sort((a, b) -> Double.compare(a.differenceScore, b.differenceScore));

        // Step 7: the top ten, or all eligible records if fewer.
        return new SimilarCaseResult(scored.subList(0, Math.min(similarCaseLimit, scored.size())), usable);
    }

    /**
     * Reads a file of patient records to classify (SR-F1-P step 6). The file needs every
     * prediction feature column; an outcome column is not needed and is ignored if present.
     * Records are returned in their original order; blank lines are skipped.
     *
     * @throws IllegalArgumentException if the file cannot be read or lacks required columns;
     *                                  then no record is classified
     */
    public List<PatientRecord> readBatch(File batchFile) {
        return readRecords(batchFile, false);
    }

    /**
     * Draws a bootstrap sample: rowCount row indices chosen at random with replacement
     * (SR-F1-T step 4).
     *
     * @throws IllegalArgumentException if rowCount is less than 1
     */
    public List<Integer> bootstrapSample(int rowCount) {
        if (rowCount < 1) {
            throw new IllegalArgumentException("A bootstrap sample needs at least one row.");
        }
        List<Integer> indices = new ArrayList<>(rowCount);
        for (int i = 0; i < rowCount; i++) {
            indices.add(random.nextInt(rowCount));
        }
        return indices;
    }

    // ----- Training steps -----

    /**
     * Reads a CSV file with a header row. Every prediction feature column, and the outcome
     * column if outcomeRequired, must be present; other columns are kept but not used.
     * If the file has no identifier column, the row number is used as the record identifier.
     * A training file (outcomeRequired) keeps every line, so row numbers in messages match the
     * file; a patient file skips blank lines.
     *
     * @throws IllegalArgumentException if the file cannot be read or required columns are missing
     */
    private List<PatientRecord> readRecords(File file, boolean outcomeRequired) {
        List<String> lines;
        try {
            lines = Files.readAllLines(file.toPath(), StandardCharsets.UTF_8);
        } catch (IOException e) {
            throw new IllegalArgumentException(fileProblem("the file " + file.getName() + " could not be read", outcomeRequired));
        }
        if (lines.isEmpty() || lines.get(0).isBlank()) {
            throw new IllegalArgumentException(fileProblem("the file " + file.getName() + " is empty", outcomeRequired));
        }

        List<String> header = parseCsvLine(lines.get(0).replace("﻿", ""));
        for (int i = 0; i < header.size(); i++) {
            header.set(i, header.get(i).trim());
        }
        List<String> missingColumns = new ArrayList<>();
        for (String feature : schema.featureOrder) {
            if (!header.contains(feature)) {
                missingColumns.add(feature);
            }
        }
        if (outcomeRequired && !header.contains(schema.outcomeColumn)) {
            missingColumns.add(schema.outcomeColumn);
        }
        if (!missingColumns.isEmpty()) {
            throw new IllegalArgumentException(fileProblem("the file is missing required column(s): "
                    + String.join(", ", missingColumns), outcomeRequired));
        }

        boolean hasIdentifier = header.contains(schema.identifierColumn);
        List<PatientRecord> result = new ArrayList<>(lines.size() - 1);
        for (int lineIndex = 1; lineIndex < lines.size(); lineIndex++) {
            if (!outcomeRequired && lines.get(lineIndex).isBlank()) {
                continue;
            }
            List<String> fields = parseCsvLine(lines.get(lineIndex));
            Map<String, String> values = new LinkedHashMap<>();
            for (int c = 0; c < header.size(); c++) {
                values.put(header.get(c), c < fields.size() ? fields.get(c) : "");
            }
            String recordId = hasIdentifier && !values.get(schema.identifierColumn).isBlank()
                    ? values.get(schema.identifierColumn).trim()
                    : "Row " + rowNumber(lineIndex);
            String outcome = outcomeRequired ? values.get(schema.outcomeColumn) : null;
            result.add(new PatientRecord(recordId, values, outcome));
        }
        return result;
    }

    /** Words a file problem for training ("Training stopped: ...") or for a patient file. */
    private static String fileProblem(String problem, boolean training) {
        return training
                ? "Training stopped: " + problem + "."
                : Character.toUpperCase(problem.charAt(0)) + problem.substring(1) + ". No records were classified.";
    }

    /**
     * Excludes records with a missing or invalid outcome label, checks that both outcome
     * categories remain, and validates the feature values of the remaining records
     * (SR-F1-T steps 1-2).
     *
     * @return the remaining records in their original order
     * @throws IllegalArgumentException if no records remain, one category is absent,
     *                                  or a non-missing value is invalid
     */
    private List<PatientRecord> validateTrainingRecords(List<PatientRecord> records) {
        List<PatientRecord> labeled = new ArrayList<>();
        List<Integer> positions = new ArrayList<>();
        boolean hasPositive = false;
        boolean hasNegative = false;
        for (int i = 0; i < records.size(); i++) {
            OutcomeLabel label = outcomeLabelOf(records.get(i));
            if (label != null) {
                labeled.add(records.get(i));
                positions.add(i);
                hasPositive |= label == OutcomeLabel.CANCER_POSITIVE;
                hasNegative |= label == OutcomeLabel.CANCER_NEGATIVE;
            }
        }
        if (labeled.isEmpty()) {
            throw new IllegalArgumentException("Training stopped: no records have a valid outcome label (0 or 1) in the "
                    + schema.outcomeColumn + " column.");
        }
        if (!hasPositive || !hasNegative) {
            throw new IllegalArgumentException("Training stopped: both outcome categories are required ("
                    + schema.outcomeColumn + " = 0 and " + schema.outcomeColumn + " = 1), but the file only contains records with "
                    + schema.outcomeColumn + " = " + (hasPositive ? "1" : "0") + ".");
        }

        List<String> errors = new ArrayList<>();
        int invalidCount = 0;
        for (int i = 0; i < labeled.size(); i++) {
            String error = labeled.get(i).validate(schema);
            if (error != null) {
                invalidCount++;
                if (errors.size() < MAX_LISTED_ERRORS) {
                    PatientRecord record = labeled.get(i);
                    String identifier = record.hasValue(schema.identifierColumn)
                            ? " (" + schema.identifierColumn + " " + record.getRecordId() + ")"
                            : "";
                    errors.add("Row " + rowNumber(positions.get(i) + 1) + identifier + ": " + error);
                }
            }
        }
        if (invalidCount > 0) {
            String heading = invalidCount > errors.size()
                    ? String.format("Training stopped: %,d record(s) have invalid values. First %d:", invalidCount, errors.size())
                    : String.format("Training stopped: %,d record(s) have invalid values:", invalidCount);
            throw new IllegalArgumentException(heading + "\n" + String.join("\n", errors));
        }
        return labeled;
    }

    /**
     * Calculates the missing-value replacement of each feature from valid, non-missing training
     * values (SR-F1-T step 3): the median of a non-binary numerical feature, and the most
     * frequent category of a binary or categorical feature, with ties resolved by the schema's
     * fixed category order.
     *
     * @throws IllegalArgumentException if a feature has no valid training values
     */
    private Map<String, String> computeReplacementValues(List<PatientRecord> records) {
        Map<String, String> replacements = new HashMap<>();
        for (String feature : schema.featureOrder) {
            String replacement = (schema.featureTypes.get(feature) == FeatureType.NON_BINARY_NUMERICAL)
                    ? median(records, feature)
                    : mostFrequentCategory(records, feature);
            if (replacement == null) {
                throw new IllegalArgumentException("Training stopped: " + feature
                        + " has no valid values in the training data, so missing values cannot be replaced.");
            }
            replacements.put(feature, replacement);
        }
        return replacements;
    }

    /**
     * Saves the schema, the trained forest (with its preprocessing settings and model identifier)
     * and the validated training records to the model file, replacing any previously saved model
     * (SR-F1-T step 7).
     *
     * The model is first written to a temporary file next to the model file, which then replaces
     * the model file in one step. If writing fails part-way, the previously saved model is kept.
     */
    private void saveModel() throws IOException {
        Path temporaryFile = modelFile.resolveSibling(modelFile.getFileName() + ".tmp");
        try {
            try (ObjectOutputStream out = new ObjectOutputStream(
                    new BufferedOutputStream(Files.newOutputStream(temporaryFile)))) {
                out.writeObject(MODEL_FILE_FORMAT);
                out.writeObject(schema);
                out.writeObject(forest);
                out.writeObject(new ArrayList<>(records));
            }
            try {
                Files.move(temporaryFile, modelFile, StandardCopyOption.REPLACE_EXISTING, StandardCopyOption.ATOMIC_MOVE);
            } catch (AtomicMoveNotSupportedException e) {
                Files.move(temporaryFile, modelFile, StandardCopyOption.REPLACE_EXISTING);
            }
        } finally {
            Files.deleteIfExists(temporaryFile);
        }
    }

    /**
     * Two schemas have the same prediction features if the feature names and order, their types
     * and their category encodings are the same, so that records are encoded identically.
     */
    private static boolean sameFeatures(DatasetSchema a, DatasetSchema b) {
        return a.featureOrder.equals(b.featureOrder)
                && a.featureTypes.equals(b.featureTypes)
                && a.encodingRules.equals(b.encodingRules);
    }

    /**
     * Range (maximum minus minimum) of a numerical feature's valid, non-missing values in the
     * training records (SR-F3 step 3).
     */
    private double rangeOf(String featureName) {
        double min = Double.POSITIVE_INFINITY;
        double max = Double.NEGATIVE_INFINITY;
        for (PatientRecord record : records) {
            if (record.hasValue(featureName)) {
                double value = Double.parseDouble(record.getValue(featureName).trim());
                min = Math.min(min, value);
                max = Math.max(max, value);
            }
        }
        return max < min ? 0 : max - min;
    }

    /**
     * Difference between two values of one comparison feature (SR-F3 step 4): for a non-binary
     * numerical feature, the absolute difference divided by the training range; for a binary or
     * categorical feature, 0 if the values match (ignoring case and surrounding spaces) and 1 otherwise.
     */
    private double featureDifference(String featureName, String a, String b, double range) {
        if (schema.featureTypes.get(featureName) == FeatureType.NON_BINARY_NUMERICAL) {
            return Math.abs(Double.parseDouble(a.trim()) - Double.parseDouble(b.trim())) / range;
        }
        return a.trim().equalsIgnoreCase(b.trim()) ? 0 : 1;
    }

    // ----- Helpers -----

    private OutcomeLabel outcomeLabelOf(PatientRecord record) {
        String value = record.getOutcomeValue();
        return value == null ? null : schema.outcomeLabelMapping.get(value.trim());
    }

    private static String median(List<PatientRecord> records, String feature) {
        List<Double> values = new ArrayList<>();
        for (PatientRecord record : records) {
            if (record.hasValue(feature)) {
                values.add(Double.parseDouble(record.getValue(feature).trim()));
            }
        }
        if (values.isEmpty()) {
            return null;
        }
        values.sort(null);
        int n = values.size();
        double median = (n % 2 == 1) ? values.get(n / 2) : (values.get(n / 2 - 1) + values.get(n / 2)) / 2.0;
        return String.valueOf(median);
    }

    private String mostFrequentCategory(List<PatientRecord> records, String feature) {
        List<String> order = schema.categoryOrder.get(feature);
        int[] counts = new int[order.size()];
        for (PatientRecord record : records) {
            if (record.hasValue(feature)) {
                String value = record.getValue(feature).trim();
                for (int i = 0; i < order.size(); i++) {
                    if (order.get(i).equalsIgnoreCase(value)) {
                        counts[i]++;
                        break;
                    }
                }
            }
        }
        int best = -1;
        for (int i = 0; i < counts.length; i++) {
            if (counts[i] > 0 && (best < 0 || counts[i] > counts[best])) {
                best = i; // strictly greater, so a tie keeps the earlier category in the fixed order
            }
        }
        return best < 0 ? null : order.get(best);
    }

    /** Row number as seen in a spreadsheet, where the header is row 1. */
    private static int rowNumber(int lineIndex) {
        return lineIndex + 1;
    }

    /** Splits one CSV line into fields; supports double-quoted fields containing commas. */
    private static List<String> parseCsvLine(String line) {
        List<String> fields = new ArrayList<>();
        StringBuilder field = new StringBuilder();
        boolean inQuotes = false;
        for (int i = 0; i < line.length(); i++) {
            char ch = line.charAt(i);
            if (inQuotes) {
                if (ch == '"' && i + 1 < line.length() && line.charAt(i + 1) == '"') {
                    field.append('"');
                    i++;
                } else if (ch == '"') {
                    inQuotes = false;
                } else {
                    field.append(ch);
                }
            } else if (ch == '"') {
                inQuotes = true;
            } else if (ch == ',') {
                fields.add(field.toString());
                field.setLength(0);
            } else {
                field.append(ch);
            }
        }
        fields.add(field.toString());
        return fields;
    }
}
