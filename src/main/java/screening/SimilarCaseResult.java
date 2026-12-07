package screening;

import java.util.List;

/**
 * The result of similar-case retrieval (SR-F3): up to ten similar training records, closest
 * first, and the comparison features that were actually used to calculate similarity.
 */
public final class SimilarCaseResult {

    public final List<SimilarCase> cases;
    public final List<String> featuresUsed;

    public SimilarCaseResult(List<SimilarCase> cases, List<String> featuresUsed) {
        this.cases = List.copyOf(cases);
        this.featuresUsed = List.copyOf(featuresUsed);
    }
}
