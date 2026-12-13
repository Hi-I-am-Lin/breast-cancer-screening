package screening;

/**
 * A training record retrieved by similar-case retrieval (SR-F3), with its overall difference
 * score from the selected patient record. A lower score means greater similarity.
 */
public final class SimilarCase {

    public final PatientRecord record;
    public final double differenceScore;

    public SimilarCase(PatientRecord record, double differenceScore) {
        this.record = record;
        this.differenceScore = differenceScore;
    }
}
