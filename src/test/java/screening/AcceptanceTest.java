package screening;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.io.File;
import java.lang.reflect.Field;
import java.lang.reflect.Method;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.LocalDateTime;
import java.time.format.DateTimeFormatter;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.Callable;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;

import javafx.application.Platform;
import javafx.fxml.FXMLLoader;
import javafx.scene.Node;
import javafx.scene.control.ComboBox;
import javafx.scene.control.Label;
import javafx.scene.control.TableView;
import javafx.scene.control.TextField;
import javafx.scene.layout.GridPane;

import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.MethodOrderer;
import org.junit.jupiter.api.Order;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.TestMethodOrder;
import org.junit.jupiter.api.io.TempDir;

/**
 * Acceptance tests for the non-functional requirements UR-N1 to UR-N3, following the
 * procedures of Assignment 3, section 4 (AT-N1, AT-N2, AT-N3).
 *
 * The model is trained on data/train.csv only; data/test.csv is used only for evaluation.
 * Models are saved in a temporary folder, so the project's model.dat is not touched.
 * The measurements are printed and saved to target/acceptance-test-report.txt.
 *
 * Run from the project root:  .\mvnw.cmd test -Dtest=AcceptanceTest
 */
@TestMethodOrder(MethodOrderer.OrderAnnotation.class)
class AcceptanceTest {

    private static final File TRAINING_FILE = new File("data/train.csv");
    private static final File TEST_FILE = new File("data/test.csv");
    private static final Path REPORT_FILE = Path.of("target", "acceptance-test-report.txt");

    private static final double MAX_RESPONSE_SECONDS = 2.0;   // UR-N1
    private static final int RESPONSE_RECORDS = 100;          // SR-N1
    private static final double MAX_TRAINING_SECONDS = 300.0; // UR-N2: 5 minutes
    private static final int TRAINING_RUNS = 5;               // SR-N2
    private static final double MIN_ACCURACY = 0.90;          // UR-N3

    private static final List<String> report = new ArrayList<>();

    @TempDir
    static Path modelFolder;

    @BeforeAll
    static void startJavaFx() throws Exception {
        CountDownLatch started = new CountDownLatch(1);
        try {
            Platform.startup(started::countDown);
        } catch (IllegalStateException alreadyStarted) {
            started.countDown();
        }
        started.await();
        report.add("Acceptance test report - " + LocalDateTime.now().format(DateTimeFormatter.ofPattern("yyyy-MM-dd HH:mm")));
        report.add("Training file: " + TRAINING_FILE + "   Test file: " + TEST_FILE);
        report.add("");
    }

    @AfterAll
    static void writeReport() throws Exception {
        Files.createDirectories(REPORT_FILE.getParent());
        Files.write(REPORT_FILE, report, StandardCharsets.UTF_8);
        System.out.println();
        report.forEach(System.out::println);
        System.out.println("Report saved to " + REPORT_FILE.toAbsolutePath());
    }

    /**
     * AT-N1 (UR-N1): train with train.csv, then submit the first 100 records of test.csv one at
     * a time through the user interface (fill in the form, press Classify). The response time of
     * each record runs from submission until its result is shown in the results table.
     */
    @Test
    @Order(1)
    void atN1_predictionResponseTime() throws Exception {
        List<PatientRecord> records = new TrainingDataset(schema(), modelFolder.resolve("n1.dat")).readBatch(TEST_FILE)
                .subList(0, RESPONSE_RECORDS);
        double[] seconds = onFxThread(() -> {
            Ui ui = new Ui(modelFolder.resolve("n1.dat"));
            ui.controller.uploadTrainingData(TRAINING_FILE);
            assertTrue(ui.message().startsWith("Completed"), "training failed: " + ui.message());

            double[] times = new double[records.size()];
            for (int i = 0; i < records.size(); i++) {
                ui.fillForm(records.get(i));
                int rowsBefore = ui.results.getItems().size();
                long submitted = System.nanoTime();
                ui.pressClassify();
                times[i] = (System.nanoTime() - submitted) / 1e9;
                assertEquals(rowsBefore + 1, ui.results.getItems().size(), "record " + (i + 1) + " was not classified");
            }
            return times;
        });

        double max = 0;
        double total = 0;
        int slowest = 0;
        for (int i = 0; i < seconds.length; i++) {
            total += seconds[i];
            if (seconds[i] > max) {
                max = seconds[i];
                slowest = i + 1;
            }
        }
        boolean passed = max <= MAX_RESPONSE_SECONDS;
        report.add("AT-N1  Prediction response time (UR-N1: each record <= 2 seconds)");
        report.add(String.format("       %d records submitted individually through the user interface", seconds.length));
        report.add(String.format("       maximum %.1f ms (record %d), average %.1f ms", max * 1000, slowest, total / seconds.length * 1000));
        report.add("       " + (passed ? "PASS" : "FAIL"));
        report.add("");
        assertTrue(passed, "slowest response time " + max + " s");
    }

    /**
     * AT-N2 (UR-N2): train a random forest of 99 trees on train.csv five times, each time starting
     * with no trained model. The training time runs from submitting the file until "Completed"
     * is displayed.
     */
    @Test
    @Order(2)
    void atN2_trainingTime() throws Exception {
        List<Double> times = new ArrayList<>();
        for (int run = 1; run <= TRAINING_RUNS; run++) {
            Path modelFile = modelFolder.resolve("n2-" + run + ".dat");
            times.add(onFxThread(() -> {
                Ui ui = new Ui(modelFile);
                assertTrue(ui.trainingDataset.getForest() == null, "a model was already loaded");
                long submitted = System.nanoTime();
                ui.controller.uploadTrainingData(TRAINING_FILE);
                double elapsed = (System.nanoTime() - submitted) / 1e9;
                assertTrue(ui.message().startsWith("Completed"), "training failed: " + ui.message());
                return elapsed;
            }));
        }

        boolean passed = times.stream().allMatch(t -> t <= MAX_TRAINING_SECONDS);
        List<String> formatted = new ArrayList<>();
        times.forEach(t -> formatted.add(String.format("%.1f s", t)));
        report.add("AT-N2  Training time (UR-N2: 99 trees on 8,000 records, each run <= 5 minutes)");
        report.add("       " + TRAINING_RUNS + " runs, each starting with no trained model: " + String.join(", ", formatted));
        report.add("       maximum " + String.format("%.1f s", times.stream().mapToDouble(Double::doubleValue).max().orElse(0)));
        report.add("       " + (passed ? "PASS" : "FAIL"));
        report.add("");
        assertTrue(passed, "training times " + times);
    }

    /**
     * AT-N3 (UR-N3): train on train.csv only, classify all 2,000 records of test.csv with the same
     * TrainingDataset::train and RandomForest::predict operations used by the user interface, and
     * compare each result with the known Cancer value. Detection recall is reported for information.
     */
    @Test
    @Order(3)
    void atN3_accuracy() {
        TrainingDataset trainingDataset = new TrainingDataset(schema(), modelFolder.resolve("n3.dat"));
        trainingDataset.train(TRAINING_FILE);
        RandomForest forest = trainingDataset.getForest();
        List<PatientRecord> testRecords = trainingDataset.readBatch(TEST_FILE);

        int truePositive = 0;
        int falsePositive = 0;
        int trueNegative = 0;
        int falseNegative = 0;
        for (PatientRecord record : testRecords) {
            boolean actualCancer = record.getValue("Cancer").trim().equals("1");   // used only for comparison
            boolean flagged = forest.predict(record).getPredictedClass() == OutcomeLabel.CANCER_POSITIVE;
            if (flagged && actualCancer) {
                truePositive++;
            } else if (flagged) {
                falsePositive++;
            } else if (actualCancer) {
                falseNegative++;
            } else {
                trueNegative++;
            }
        }
        int total = testRecords.size();
        int correct = truePositive + trueNegative;
        double accuracy = (double) correct / total;
        double recall = (double) truePositive / (truePositive + falseNegative);
        boolean passed = accuracy >= MIN_ACCURACY;

        report.add("AT-N3  Accuracy (UR-N3: at least 90% of the separate test records classified correctly)");
        report.add(String.format("       %,d test records (%,d Cancer = 1, %,d Cancer = 0)", total,
                truePositive + falseNegative, trueNegative + falsePositive));
        report.add(String.format("       accuracy %.2f%% (%,d of %,d correct; at least %,d needed)", accuracy * 100, correct, total,
                (int) Math.ceil(MIN_ACCURACY * total)));
        report.add(String.format("       detection recall %.2f%% (%d of %d cancer records flagged) - for information",
                recall * 100, truePositive, truePositive + falseNegative));
        report.add("       confusion matrix (prediction x reality):");
        report.add(String.format("                                 Cancer = 1   Cancer = 0"));
        report.add(String.format("         Further evaluation      %10d   %10d", truePositive, falsePositive));
        report.add(String.format("         No cancer flag          %10d   %10d", falseNegative, trueNegative));
        report.add("       " + (passed ? "PASS" : "FAIL"));
        report.add("");
        assertEquals(2000, total, "test.csv should contain 2,000 records");
        assertTrue(passed, "accuracy " + accuracy);
    }

    // ----- Helpers -----

    /** The application's dataset schema, as defined in MainApp. */
    private static DatasetSchema schema() {
        try {
            Method createSchema = MainApp.class.getDeclaredMethod("createSchema");
            createSchema.setAccessible(true);
            return (DatasetSchema) createSchema.invoke(null);
        } catch (ReflectiveOperationException e) {
            throw new IllegalStateException(e);
        }
    }

    private static <T> T onFxThread(Callable<T> action) throws Exception {
        CompletableFuture<T> result = new CompletableFuture<>();
        Platform.runLater(() -> {
            try {
                result.complete(action.call());
            } catch (Throwable t) {
                result.completeExceptionally(t);
            }
        });
        return result.get(10, TimeUnit.MINUTES);
    }

    /** The real main window (main-view.fxml) connected to a controller and a training dataset. */
    private static final class Ui {
        final ApplicationView view;
        final ApplicationController controller;
        final TrainingDataset trainingDataset;
        final TableView<PredictionResult> results;
        private final Label messageLabel;
        private final GridPane form;
        private final TextField patientIdField;

        @SuppressWarnings("unchecked")
        Ui(Path modelFile) throws Exception {
            FXMLLoader loader = new FXMLLoader(MainApp.class.getResource("main-view.fxml"));
            loader.load();
            view = loader.getController();
            trainingDataset = new TrainingDataset(schema(), modelFile);
            controller = new ApplicationController(view, trainingDataset);
            view.setController(controller);
            results = (TableView<PredictionResult>) field("resultsTable");
            messageLabel = (Label) field("messageLabel");
            form = (GridPane) field("recordForm");
            patientIdField = (TextField) field("patientIdField");
        }

        String message() {
            return messageLabel.getText();
        }

        /** Types a record into the form; a missing value is left blank or "(not provided)". */
        @SuppressWarnings("unchecked")
        void fillForm(PatientRecord record) {
            patientIdField.setText(record.getRecordId());
            for (Node node : form.getChildren()) {
                if (node == patientIdField || node.getId() == null) {
                    continue;
                }
                String value = record.getValue(node.getId());
                if (node instanceof TextField textField) {
                    textField.setText(value == null ? "" : value);
                } else if (node instanceof ComboBox<?> comboBox) {
                    ((ComboBox<String>) comboBox).setValue(value == null ? "(not provided)" : value.trim());
                }
            }
        }

        /** Presses the Classify button. */
        void pressClassify() throws Exception {
            Method handler = ApplicationView.class.getDeclaredMethod("handleClassify");
            handler.setAccessible(true);
            handler.invoke(view);
        }

        private Object field(String name) throws Exception {
            Field field = ApplicationView.class.getDeclaredField(name);
            field.setAccessible(true);
            return field.get(view);
        }
    }
}
