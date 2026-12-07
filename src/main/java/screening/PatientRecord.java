package screening;

import java.io.Serializable;
import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * One patient's record: an identifier, the original feature values exactly as read or entered,
 * and the known outcome value if there is one.
 *
 * The record itself is never changed. validate checks the values against the schema, and
 * encode produces a separate numeric vector for the decision trees.
 *
 * A value is missing when it is empty or contains only spaces. Before checking or encoding,
 * leading and trailing spaces are ignored and category names are matched without regard to case.
 */
public class PatientRecord implements Serializable {

    private static final long serialVersionUID = 1L;

    private final String recordId;
    /** Original values by column name, exactly as read or entered. */
    private final Map<String, String> values;
    /** Original outcome value (e.g. "0" or "1"), or null if the record has none. */
    private final String outcomeValue;

    public PatientRecord(String recordId, Map<String, String> values, String outcomeValue) {
        this.recordId = recordId;
        this.values = Collections.unmodifiableMap(new LinkedHashMap<>(values));
        this.outcomeValue = outcomeValue;
    }

    public String getRecordId() {
        return recordId;
    }

    /**
     * Returns the original value of a feature, or null if the value is missing.
     */
    public String getValue(String featureName) {
        return hasValue(featureName) ? values.get(featureName) : null;
    }

    /**
     * Returns true if the feature has a non-missing value.
     */
    public boolean hasValue(String featureName) {
        String value = values.get(featureName);
        return value != null && !value.isBlank();
    }

    public String getOutcomeValue() {
        return outcomeValue;
    }

    /**
     * Checks every non-missing prediction feature value against the schema (SR-F1-T step 2,
     * SR-F1-P step 1). Missing values are allowed.
     *
     * @return null if all values are valid; otherwise a message naming every invalid value
     */
    public String validate(DatasetSchema schema) {
        List<String> problems = new ArrayList<>();
        for (String feature : schema.featureOrder) {
            if (!hasValue(feature)) {
                continue;
            }
            String value = values.get(feature).trim();
            String problem = (schema.featureTypes.get(feature) == FeatureType.NON_BINARY_NUMERICAL)
                    ? checkNumber(value, schema.numericalBounds.get(feature))
                    : checkCategory(value, feature, schema);
            if (problem != null) {
                problems.add(feature + " = \"" + value + "\" (" + problem + ")");
            }
        }
        return problems.isEmpty() ? null : "Invalid value(s): " + String.join("; ", problems);
    }

    /**
     * Converts the record to a numeric vector in schema.featureOrder (SR-F1-P step 2).
     * A missing value is replaced by the saved replacement value; nothing is recalculated
     * from this record, and the record itself is not changed.
     *
     * @param replacementValues saved replacement value of each feature, as an original value
     *                          such as "25.0" or "No"
     * @throws IllegalArgumentException if a value cannot be encoded with the schema
     */
    public List<Double> encode(DatasetSchema schema, Map<String, String> replacementValues) {
        List<Double> vector = new ArrayList<>(schema.featureOrder.size());
        for (String feature : schema.featureOrder) {
            String value = hasValue(feature) ? values.get(feature).trim() : replacementValues.get(feature);
            if (value == null) {
                throw new IllegalArgumentException("No replacement value is available for the missing " + feature + ".");
            }
            vector.add(encodeValue(feature, value.trim(), schema));
        }
        return vector;
    }

    // ----- Helpers -----

    private static double encodeValue(String feature, String value, DatasetSchema schema) {
        if (schema.featureTypes.get(feature) == FeatureType.NON_BINARY_NUMERICAL) {
            Double number = parseNumber(value);
            if (number == null) {
                throw new IllegalArgumentException(feature + " = \"" + value + "\" cannot be encoded: not a number.");
            }
            return number;
        }
        Integer code = lookupCategory(schema.encodingRules.get(feature), value);
        if (code == null) {
            throw new IllegalArgumentException(feature + " = \"" + value + "\" cannot be encoded: unknown category.");
        }
        return code;
    }

    /** Returns a description of the problem, or null if the number is valid. */
    private static String checkNumber(String value, double[] bounds) {
        Double number = parseNumber(value);
        if (number == null) {
            return "not a number";
        }
        if (bounds != null && (number < bounds[0] || number > bounds[1])) {
            return Double.isInfinite(bounds[1])
                    ? "must be at least " + format(bounds[0])
                    : "must be between " + format(bounds[0]) + " and " + format(bounds[1]);
        }
        return null;
    }

    /** Returns a description of the problem, or null if the category is valid. */
    private static String checkCategory(String value, String feature, DatasetSchema schema) {
        if (lookupCategory(schema.encodingRules.get(feature), value) != null) {
            return null;
        }
        List<String> allowed = schema.categoryOrder.get(feature);
        if (allowed == null && schema.encodingRules.get(feature) != null) {
            allowed = new ArrayList<>(schema.encodingRules.get(feature).keySet());
        }
        return allowed == null ? "unknown category" : "allowed: " + String.join(", ", allowed);
    }

    /** Parses a finite number, or returns null. */
    private static Double parseNumber(String value) {
        try {
            double number = Double.parseDouble(value);
            return Double.isFinite(number) ? number : null;
        } catch (NumberFormatException e) {
            return null;
        }
    }

    /** Finds the encoded number of a category, ignoring case, or returns null. */
    private static Integer lookupCategory(Map<String, Integer> rules, String value) {
        if (rules == null) {
            return null;
        }
        for (Map.Entry<String, Integer> rule : rules.entrySet()) {
            if (rule.getKey().equalsIgnoreCase(value)) {
                return rule.getValue();
            }
        }
        return null;
    }

    /** Formats a bound without a trailing ".0" for whole numbers. */
    private static String format(double number) {
        return number == Math.rint(number) ? String.valueOf((long) number) : String.valueOf(number);
    }
}
