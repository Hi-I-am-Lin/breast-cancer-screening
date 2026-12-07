package screening;

import java.io.File;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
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
 * Implemented so far: training (SR-F1-T steps 1-6) and the start-up check for a saved model.
 */
public class TrainingDataset {

    /** Number of decision trees in the forest (UR-N2, SR-F1-T step 4). */
    private final int treeCount = 99;
    /** Invalid records listed in the error message when training stops (the rest are counted). */
    private static final int MAX_LISTED_ERRORS = 5;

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
     *
     * @throws IllegalArgumentException if the file cannot be read or required columns are missing
     */
    private List<PatientRecord> readRecords(File file, boolean outcomeRequired) {
        List<String> lines;
        try {
            lines = Files.readAllLines(file.toPath(), StandardCharsets.UTF_8);
        } catch (IOException e) {
            throw new IllegalArgumentException("Training stopped: the file " + file.getName() + " could not be read.");
        }
        if (lines.isEmpty() || lines.get(0).isBlank()) {
            throw new IllegalArgumentException("Training stopped: the file " + file.getName() + " is empty.");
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
            throw new IllegalArgumentException("Training stopped: the file is missing required column(s): "
                    + String.join(", ", missingColumns) + ".");
        }

        boolean hasIdentifier = header.contains(schema.identifierColumn);
        List<PatientRecord> result = new ArrayList<>(lines.size() - 1);
        for (int lineIndex = 1; lineIndex < lines.size(); lineIndex++) {
            List<String> fields = parseCsvLine(lines.get(lineIndex));
            Map<String, String> values = new LinkedHashMap<>();
            for (int c = 0; c < header.size(); c++) {
                values.put(header.get(c), c < fields.size() ? fields.get(c) : "");
            }
            String recordId = hasIdentifier && !values.get(schema.identifierColumn).isBlank()
                    ? values.get(schema.identifierColumn).trim()
                    : "Row " + rowNumber(lineIndex);
            String outcome = header.contains(schema.outcomeColumn) ? values.get(schema.outcomeColumn) : null;
            result.add(new PatientRecord(recordId, values, outcome));
        }
        return result;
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
