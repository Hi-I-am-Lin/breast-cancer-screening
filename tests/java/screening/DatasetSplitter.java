package screening;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Random;

/**
 * Test-data tool (Assignment 3, section 1.1): splits the Breast Cancer Prediction Dataset once
 * into a training set and a separate test set, stratified by the Cancer column, 80/20.
 *
 * - Each outcome class is shuffled with a fixed random seed and its first 80% goes to the
 *   training set, so both sets keep the class proportions of the full dataset.
 * - Every patient appears in exactly one set.
 * - The same seed always gives the same two files, so results can be reproduced.
 * - Rows are copied unchanged (including missing values) and keep their original order.
 *
 * Run from the project root:
 *   .\mvnw.cmd test-compile
 *   java -cp target/test-classes screening.DatasetSplitter
 */
public class DatasetSplitter {

    static final long SEED = 370;
    static final double TRAINING_SHARE = 0.8;
    static final Path SOURCE = Path.of("data", "breast_cancer_prediction.csv");
    static final Path TRAINING_FILE = Path.of("data", "train.csv");
    static final Path TEST_FILE = Path.of("data", "test.csv");
    static final String OUTCOME_COLUMN = "Cancer";
    static final String LINE_END = "\r\n"; // same line endings as the source file

    public static void main(String[] args) throws IOException {
        List<String> lines = Files.readAllLines(SOURCE, StandardCharsets.UTF_8);
        String header = lines.get(0);
        int outcomeIndex = List.of(header.split(",", -1)).indexOf(OUTCOME_COLUMN);

        // Row numbers (1 = first record) of each outcome class, in file order.
        List<Integer> negative = new ArrayList<>();
        List<Integer> positive = new ArrayList<>();
        for (int row = 1; row < lines.size(); row++) {
            String outcome = lines.get(row).split(",", -1)[outcomeIndex].trim();
            if (outcome.equals("1")) {
                positive.add(row);
            } else if (outcome.equals("0")) {
                negative.add(row);
            } else {
                throw new IllegalStateException("Row " + row + " has no valid Cancer value: " + outcome);
            }
        }

        Random random = new Random(SEED);
        Collections.shuffle(negative, random);
        Collections.shuffle(positive, random);
        int negativeForTraining = (int) Math.round(negative.size() * TRAINING_SHARE);
        int positiveForTraining = (int) Math.round(positive.size() * TRAINING_SHARE);

        List<Integer> trainingRows = new ArrayList<>(negative.subList(0, negativeForTraining));
        trainingRows.addAll(positive.subList(0, positiveForTraining));
        List<Integer> testRows = new ArrayList<>(negative.subList(negativeForTraining, negative.size()));
        testRows.addAll(positive.subList(positiveForTraining, positive.size()));
        Collections.sort(trainingRows);
        Collections.sort(testRows);

        write(TRAINING_FILE, header, lines, trainingRows);
        write(TEST_FILE, header, lines, testRows);

        System.out.printf("%s: %,d records (No cancer %,d, Cancer %,d)%n", TRAINING_FILE,
                trainingRows.size(), negativeForTraining, positiveForTraining);
        System.out.printf("%s: %,d records (No cancer %,d, Cancer %,d)%n", TEST_FILE,
                testRows.size(), negative.size() - negativeForTraining, positive.size() - positiveForTraining);
    }

    private static void write(Path file, String header, List<String> lines, List<Integer> rows) throws IOException {
        StringBuilder text = new StringBuilder(header).append(LINE_END);
        for (int row : rows) {
            text.append(lines.get(row)).append(LINE_END);
        }
        Files.writeString(file, text, StandardCharsets.UTF_8);
    }
}
