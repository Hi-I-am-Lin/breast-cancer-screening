package screening;

/**
 * One row of a decision summary (SR-F2): a prediction feature, the patient's original value,
 * the replacement value used if the original was missing, and the number of trees whose
 * decision path checked that feature.
 */
public final class CheckedFeature {

    public final String featureName;
    /** The patient's original value, or null if it was missing. */
    public final String originalValue;
    /** The saved replacement value used when the original value was missing; otherwise null. */
    public final String replacementValue;
    /** Number of trees (out of 99) whose decision path checked this feature. */
    public final int treeCount;

    public CheckedFeature(String featureName, String originalValue, String replacementValue, int treeCount) {
        this.featureName = featureName;
        this.originalValue = originalValue;
        this.replacementValue = replacementValue;
        this.treeCount = treeCount;
    }
}
