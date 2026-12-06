package screening;

/**
 * The two classification outcomes of the screening model.
 */
public enum OutcomeLabel {
    /** Shown to users as "Further Medical Evaluation Recommended". */
    CANCER_POSITIVE,
    /** Shown to users as "No Cancer Flag Detected". */
    CANCER_NEGATIVE
}
