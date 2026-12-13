package screening;

/**
 * The kinds of prediction feature defined in the dataset schema.
 */
public enum FeatureType {
    /** A numerical feature with more than two values, e.g. BMI. Split with "value <= threshold". */
    NON_BINARY_NUMERICAL,
    /** A categorical feature with exactly two categories, e.g. Yes / No. Split by category subset. */
    BINARY,
    /** A categorical feature with more than two categories, e.g. Low / Moderate / High. Split by category subset. */
    CATEGORICAL
}
