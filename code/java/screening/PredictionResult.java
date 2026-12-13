package screening;

import java.util.Collections;
import java.util.EnumMap;
import java.util.Map;

/**
 * The outcome of classifying one patient record (SR-F1-P): either a classification with the
 * per-class vote counts and the identity of the model that produced it, or an error message
 * explaining why the record could not be classified.
 */
public class PredictionResult {

    private static final String POSITIVE_MESSAGE = "Further Medical Evaluation Recommended";
    private static final String NEGATIVE_MESSAGE = "No Cancer Flag Detected";

    private final PatientRecord record;
    private final String modelId;
    private final OutcomeLabel predictedClass;
    private final Map<OutcomeLabel, Integer> voteCounts;
    private final String errorMessage;

    /** Creates the result of a successful classification. */
    public PredictionResult(PatientRecord record, String modelId, OutcomeLabel predictedClass,
                            Map<OutcomeLabel, Integer> voteCounts) {
        this.record = record;
        this.modelId = modelId;
        this.predictedClass = predictedClass;
        this.voteCounts = Collections.unmodifiableMap(new EnumMap<>(voteCounts));
        this.errorMessage = null;
    }

    /** Creates the result of a record that could not be classified. */
    public PredictionResult(PatientRecord record, String errorMessage) {
        this.record = record;
        this.modelId = null;
        this.predictedClass = null;
        this.voteCounts = Collections.emptyMap();
        this.errorMessage = errorMessage;
    }

    /** Returns true if the record was classified, false if it has an error message instead. */
    public boolean isValid() {
        return errorMessage == null;
    }

    public PatientRecord getRecord() {
        return record;
    }

    /** Identity of the model that classified the record, or null if it was not classified. */
    public String getModelId() {
        return modelId;
    }

    /** The predicted class, or null if the record was not classified. */
    public OutcomeLabel getPredictedClass() {
        return predictedClass;
    }

    /** Number of trees that voted for each class; empty if the record was not classified. */
    public Map<OutcomeLabel, Integer> getVoteCounts() {
        return voteCounts;
    }

    /**
     * Returns the text shown to the user: "Further Medical Evaluation Recommended" or
     * "No Cancer Flag Detected" for a classified record, otherwise the error message.
     */
    public String getMessage() {
        if (!isValid()) {
            return errorMessage;
        }
        return predictedClass == OutcomeLabel.CANCER_POSITIVE ? POSITIVE_MESSAGE : NEGATIVE_MESSAGE;
    }
}
