package screening;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.List;
import java.util.Map;

import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

/**
 * Unit tests for {@link PatientRecord} validation and encoding using schema A.
 * Covers PA-1 valid, missing, malformed, category, range and Age boundary cases, plus PA-2
 * complete and imputed encoding cases.
 */
public class PatientRecordTest {

    private DatasetSchema schema;
    private Map<String, String> replacementValues;
    private PatientRecord valid;
    private PatientRecord missingBmi;
    private PatientRecord badNumber;
    private PatientRecord badCategory;
    private PatientRecord ageAtLimit;
    private PatientRecord ageAboveLimit;
    private PatientRecord ageOutOfRange;
    private PatientRecord allMissing;

    @BeforeEach
    void setUp() {
        schema = new DatasetSchema(
                List.of("BMI", "Age", "Family_History"),
                Map.of(
                        "BMI", FeatureType.NON_BINARY_NUMERICAL,
                        "Age", FeatureType.NON_BINARY_NUMERICAL,
                        "Family_History", FeatureType.BINARY),
                Map.of(
                        "BMI", new double[] {10.0, 80.0},
                        "Age", new double[] {0.0, 120.0}),
                Map.of("Family_History", List.of("No", "Yes")),
                Map.of("Family_History", Map.of("No", 0, "Yes", 1)),
                "Patient_ID",
                "Cancer",
                Map.of());

        replacementValues = Map.of(
                "BMI", "25.0",
                "Age", "50",
                "Family_History", "No");

        valid = record("100013", Map.of(
                "BMI", "31.2",
                "Age", "54",
                "Family_History", "Yes"));
        missingBmi = record("100014", Map.of(
                "Age", "60",
                "Family_History", "No"));
        badNumber = record("100015", Map.of(
                "BMI", "abc",
                "Age", "60",
                "Family_History", "No"));
        badCategory = record("100016", Map.of(
                "BMI", "25.0",
                "Age", "60",
                "Family_History", "Maybe"));
        ageAtLimit = record("100032", Map.of(
                "BMI", "25.0",
                "Age", "120",
                "Family_History", "No"));
        ageAboveLimit = record("100033", Map.of(
                "BMI", "25.0",
                "Age", "121",
                "Family_History", "No"));
        ageOutOfRange = record("100017", Map.of(
                "BMI", "25.0",
                "Age", "150",
                "Family_History", "No"));
        allMissing = record("100018", Map.of());
    }

    // Equivalence partition: a fully valid record; expected to have no validation error.
    @Test
    @DisplayName("PA-1a - validate a valid record")
    void validate_validRecord_returnsNull() {
        assertNull(valid.validate(schema));
    }

    // Equivalence partition: a missing value is allowed; expected to have no validation error.
    @Test
    @DisplayName("PA-1b - validate a record with missing BMI")
    void validate_missingBmi_returnsNull() {
        assertNull(missingBmi.validate(schema));
    }

    // Equivalence partition: a non-numeric numerical value; expected to name BMI.
    @Test
    @DisplayName("PA-1c - validate a non-numeric BMI")
    void validate_badNumber_returnsErrorNamingBmi() {
        assertErrorNames(badNumber.validate(schema), "BMI");
    }

    // Equivalence partition: an undefined category; expected to name Family_History.
    @Test
    @DisplayName("PA-1d - validate an undefined category")
    void validate_badCategory_returnsErrorNamingFamilyHistory() {
        assertErrorNames(badCategory.validate(schema), "Family_History");
    }

    // Boundary: an age exactly at the inclusive maximum of 120; expected to have no validation error.
    @Test
    @DisplayName("PA-1e - validate an age at the upper limit")
    void validate_ageAtLimit_returnsNull() {
        assertNull(ageAtLimit.validate(schema));
    }

    // Boundary: an age just above the inclusive maximum of 120; expected to name Age.
    @Test
    @DisplayName("PA-1f - validate an age just above the upper limit")
    void validate_ageAboveLimit_returnsErrorNamingAge() {
        assertErrorNames(ageAboveLimit.validate(schema), "Age");
    }

    // Equivalence partition: an age far outside the allowed range; expected to name Age.
    @Test
    @DisplayName("PA-1g - validate an age outside the allowed range")
    void validate_ageOutOfRange_returnsErrorNamingAge() {
        assertErrorNames(ageOutOfRange.validate(schema), "Age");
    }

    // Equivalence partition: every value is present; expected to encode in schema order.
    @Test
    @DisplayName("PA-2a - encode a complete record")
    void encode_validRecord_returnsEncodedValues() {
        assertEquals(List.of(31.2, 54.0, 1.0), valid.encode(schema, replacementValues));
    }

    // Equivalence partition: one missing value is replaced; expected to encode without mutating the record.
    @Test
    @DisplayName("PA-2b - encode a record with missing BMI")
    void encode_missingBmi_returnsReplacementAndLeavesRecordUnchanged() {
        assertEquals(List.of(25.0, 60.0, 0.0), missingBmi.encode(schema, replacementValues));
        assertFalse(missingBmi.hasValue("BMI"));
    }

    // Boundary: every value is missing; expected to use every replacement value.
    @Test
    @DisplayName("PA-2c - encode a record with all values missing")
    void encode_allMissing_returnsAllReplacementValues() {
        assertEquals(List.of(25.0, 50.0, 0.0), allMissing.encode(schema, replacementValues));
    }

    // Checks that an error message is returned and that it names the given feature.
    private static void assertErrorNames(String errorMessage, String feature) {
        assertNotNull(errorMessage, "an error message is returned");
        assertTrue(errorMessage.contains(feature), errorMessage);
    }

    // The plan's missingBMI and ageOutofRange spellings are normalized to camelCase in this test.
    private static PatientRecord record(String recordId, Map<String, String> values) {
        return new PatientRecord(recordId, values, null);
    }
}
