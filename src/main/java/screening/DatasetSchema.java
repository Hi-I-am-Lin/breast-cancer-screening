package screening;

import java.io.Serializable;
import java.util.List;
import java.util.Map;

/**
 * The dataset schema: which prediction features exist, in which fixed order, their types,
 * valid values, encoding rules and the outcome label meanings. Holds data only.
 */
public final class DatasetSchema implements Serializable {

    private static final long serialVersionUID = 1L;

    /** Prediction features in their fixed order; the index of a feature in an encoded vector. */
    public final List<String> featureOrder;
    /** Type of each prediction feature. */
    public final Map<String, FeatureType> featureTypes;
    /** Inclusive valid range {minimum, maximum} of each non-binary numerical feature. */
    public final Map<String, double[]> numericalBounds;
    /** Fixed category order of each binary or categorical feature (used to resolve ties). */
    public final Map<String, List<String>> categoryOrder;
    /** Encoded number of each category of each binary or categorical feature. */
    public final Map<String, Map<String, Integer>> encodingRules;
    /** Name of the record identifier column, e.g. Patient_ID. */
    public final String identifierColumn;
    /** Name of the outcome label column, e.g. Cancer. */
    public final String outcomeColumn;
    /** Meaning of each valid outcome value, e.g. "1" -> CANCER_POSITIVE. */
    public final Map<String, OutcomeLabel> outcomeLabelMapping;

    public DatasetSchema(List<String> featureOrder,
                         Map<String, FeatureType> featureTypes,
                         Map<String, double[]> numericalBounds,
                         Map<String, List<String>> categoryOrder,
                         Map<String, Map<String, Integer>> encodingRules,
                         String identifierColumn,
                         String outcomeColumn,
                         Map<String, OutcomeLabel> outcomeLabelMapping) {
        this.featureOrder = List.copyOf(featureOrder);
        this.featureTypes = Map.copyOf(featureTypes);
        this.numericalBounds = Map.copyOf(numericalBounds);
        this.categoryOrder = Map.copyOf(categoryOrder);
        this.encodingRules = Map.copyOf(encodingRules);
        this.identifierColumn = identifierColumn;
        this.outcomeColumn = outcomeColumn;
        this.outcomeLabelMapping = Map.copyOf(outcomeLabelMapping);
    }
}
