package screening;

import java.util.Set;

/**
 * A candidate split of a decision-tree node, returned by DecisionTree::findBestSplit.
 * For a non-binary numerical feature, records with value <= threshold go to the left branch
 * and categories is null. For a binary or categorical feature, records whose encoded category
 * is in categories go to the left branch.
 */
public final class Split {

    public final int featureIndex;
    public final double threshold;
    public final Set<Integer> categories;
    public final double weightedGini;

    public Split(int featureIndex, double threshold, Set<Integer> categories, double weightedGini) {
        this.featureIndex = featureIndex;
        this.threshold = threshold;
        this.categories = categories;
        this.weightedGini = weightedGini;
    }
}
