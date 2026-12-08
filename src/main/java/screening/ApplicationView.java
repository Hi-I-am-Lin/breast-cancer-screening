package screening;

import java.io.File;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.IdentityHashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;

import javafx.application.Platform;
import javafx.beans.property.SimpleObjectProperty;
import javafx.beans.property.SimpleStringProperty;
import javafx.collections.FXCollections;
import javafx.collections.ObservableList;
import javafx.collections.transformation.SortedList;
import javafx.fxml.FXML;
import javafx.scene.Node;
import javafx.scene.control.Alert;
import javafx.scene.control.Button;
import javafx.scene.control.ButtonBar;
import javafx.scene.control.ButtonType;
import javafx.scene.control.CheckBox;
import javafx.scene.control.ComboBox;
import javafx.scene.control.DialogPane;
import javafx.scene.control.Label;
import javafx.scene.control.ProgressIndicator;
import javafx.scene.control.TableCell;
import javafx.scene.control.TableColumn;
import javafx.scene.control.TableRow;
import javafx.scene.control.TableView;
import javafx.scene.control.TextField;
import javafx.scene.control.Tooltip;
import javafx.scene.layout.FlowPane;
import javafx.scene.layout.GridPane;
import javafx.stage.FileChooser;
import javafx.stage.Window;

/**
 * View component: captures user input and displays messages and results.
 * The layout is defined in main-view.fxml; this class is its FXML controller.
 *
 * It provides the start-up choice, loading the saved model, training from a chosen file,
 * classifying an entered record or an uploaded file with the results table, the decision summary,
 * similar-case retrieval, and the message bar with a busy indicator.
 */
public class ApplicationView {

    /** Shown in a drop-down list when the user does not provide a value. */
    private static final String NOT_PROVIDED = "(not provided)";

    private static final String CONTINUE_WITH_PREVIOUS_MODEL = "Continue with previous model";
    private static final String TRAIN_NEW_MODEL = "Train new model";

    /** Number of trees in the forest, shown in the decision summary ("68 of 99 trees"). */
    private static final int TREE_COUNT = 99;
    private static final String POSITIVE_STYLE = "result-positive";
    private static final String ERROR_STYLE = "result-error";

    private ApplicationController controller;
    /** The classification result the user selected for review, or null. */
    private PredictionResult selectedResult;
    /** Classification results in their original order; the table shows a sortable view of this list. */
    private final ObservableList<PredictionResult> results = FXCollections.observableArrayList();
    /** Original position (1, 2, ...) of each result, shown in the # column even when the table is sorted. */
    private final Map<PredictionResult, Integer> originalPosition = new IdentityHashMap<>();

    @FXML private Button trainButton;
    @FXML private Button uploadPatientFileButton;
    @FXML private Button classifyButton;
    @FXML private TableView<PredictionResult> resultsTable;
    @FXML private TableColumn<PredictionResult, String> rowNumberColumn;
    @FXML private TableColumn<PredictionResult, String> patientIdColumn;
    @FXML private TableColumn<PredictionResult, PredictionResult> resultColumn;
    @FXML private TableColumn<PredictionResult, String> positiveVotesColumn;
    @FXML private TableColumn<PredictionResult, String> negativeVotesColumn;
    @FXML private TableView<CheckedFeature> summaryTable;
    @FXML private TableColumn<CheckedFeature, String> summaryRankColumn;
    @FXML private TableColumn<CheckedFeature, String> summaryFeatureColumn;
    @FXML private TableColumn<CheckedFeature, String> summaryValueColumn;
    @FXML private TableColumn<CheckedFeature, String> summaryCountColumn;
    @FXML private TableView<SimilarCase> similarCasesTable;
    @FXML private TableColumn<SimilarCase, String> similarRankColumn;
    @FXML private TableColumn<SimilarCase, String> similarIdColumn;
    @FXML private TableColumn<SimilarCase, String> similarValuesColumn;
    @FXML private TableColumn<SimilarCase, String> similarOutcomeColumn;
    @FXML private TableColumn<SimilarCase, String> similarScoreColumn;
    @FXML private Label featuresUsedLabel;

    /** Comparison features the user chose for the latest similar-case request (empty for the default). */
    private List<String> requestedComparisonFeatures = List.of();
    /** Features used by the similar cases currently shown. */
    private List<String> shownComparisonFeatures = List.of();
    @FXML private ProgressIndicator busyIndicator;
    @FXML private Label messageLabel;
    @FXML private GridPane recordForm;
    @FXML private TextField patientIdField;
    @FXML private FlowPane comparisonFeaturePane;

    /**
     * Called by FXMLLoader after the layout has been loaded.
     */
    @FXML
    private void initialize() {
        for (Node node : recordForm.getChildren()) {
            if (node instanceof ComboBox<?> comboBox && node.getId() != null) {
                @SuppressWarnings("unchecked")
                ComboBox<String> choices = (ComboBox<String>) comboBox;
                choices.getItems().add(0, NOT_PROVIDED);
                choices.setValue(NOT_PROVIDED);
            }
        }
        // One check box per prediction feature, in the same order as the form.
        for (Node node : featureInputs()) {
            CheckBox checkBox = new CheckBox(node.getId());
            checkBox.setMnemonicParsing(false); // show the underscores in names such as Family_History
            comparisonFeaturePane.getChildren().add(checkBox);
        }
        setUpResultsTable();
        setUpSummaryTable();
        setUpSimilarCasesTable();
    }

    /**
     * Shows one similar training record per row: rank, Patient ID, its values of the comparison
     * features used, its known outcome and its difference score.
     */
    private void setUpSimilarCasesTable() {
        similarRankColumn.setCellFactory(column -> new TableCell<>() {
            @Override
            protected void updateItem(String item, boolean empty) {
                super.updateItem(item, empty);
                setText(empty ? null : String.valueOf(getIndex() + 1));
            }
        });
        similarIdColumn.setCellValueFactory(cell -> new SimpleStringProperty(cell.getValue().record.getRecordId()));
        similarValuesColumn.setCellValueFactory(cell -> {
            List<String> values = new ArrayList<>();
            for (String feature : shownComparisonFeatures) {
                values.add(feature + " = " + cell.getValue().record.getValue(feature).trim());
            }
            return new SimpleStringProperty(String.join("; ", values));
        });
        similarOutcomeColumn.setCellValueFactory(cell -> {
            String outcome = cell.getValue().record.getOutcomeValue().trim();
            return new SimpleStringProperty(outcome + ("1".equals(outcome) ? " (Cancer)" : " (No cancer)"));
        });
        similarScoreColumn.setCellValueFactory(cell ->
                new SimpleStringProperty(String.format("%.3f", cell.getValue().differenceScore)));
    }

    /**
     * Shows one checked feature per row: rank, name, the patient's original value (or "missing"
     * with the replacement value used) and the number of trees that checked it.
     */
    private void setUpSummaryTable() {
        summaryRankColumn.setCellFactory(column -> new TableCell<>() {
            @Override
            protected void updateItem(String item, boolean empty) {
                super.updateItem(item, empty);
                setText(empty ? null : String.valueOf(getIndex() + 1));
            }
        });
        summaryFeatureColumn.setCellValueFactory(cell -> new SimpleStringProperty(cell.getValue().featureName));
        summaryValueColumn.setCellValueFactory(cell -> {
            CheckedFeature feature = cell.getValue();
            return new SimpleStringProperty(feature.originalValue != null
                    ? feature.originalValue
                    : "missing (replaced with " + feature.replacementValue + ")");
        });
        summaryCountColumn.setCellValueFactory(cell ->
                new SimpleStringProperty(cell.getValue().treeCount + " of " + TREE_COUNT + " trees"));
    }

    /**
     * Shows each classification result in one row. "Further Medical Evaluation Recommended" rows
     * are highlighted and error rows are greyed out. Selecting a row selects that result.
     *
     * The rows are shown in their original order. Clicking the Result header sorts them by result
     * (flagged records first, then unflagged, then errors); clicking again reverses the order, and
     * a third click returns to the original order. The # column always shows the original position.
     */
    private void setUpResultsTable() {
        SortedList<PredictionResult> sortedResults = new SortedList<>(results);
        sortedResults.comparatorProperty().bind(resultsTable.comparatorProperty());
        resultsTable.setItems(sortedResults);

        rowNumberColumn.setCellValueFactory(cell ->
                new SimpleStringProperty(String.valueOf(originalPosition.get(cell.getValue()))));
        patientIdColumn.setCellValueFactory(cell -> {
            String id = cell.getValue().getRecord().getRecordId();
            return new SimpleStringProperty(id == null || id.isBlank() ? "—" : id);
        });
        resultColumn.setCellValueFactory(cell -> new SimpleObjectProperty<>(cell.getValue()));
        resultColumn.setCellFactory(column -> new TableCell<>() {
            @Override
            protected void updateItem(PredictionResult item, boolean empty) {
                super.updateItem(item, empty);
                setText(empty || item == null ? null : item.getMessage());
                setTooltip(empty || item == null ? null : new Tooltip(item.getMessage()));
            }
        });
        resultColumn.setSortable(true);
        resultColumn.setComparator(Comparator.comparingInt(ApplicationView::resultRank)
                .thenComparingInt(originalPosition::get));
        positiveVotesColumn.setCellValueFactory(cell -> votes(cell.getValue(), OutcomeLabel.CANCER_POSITIVE));
        negativeVotesColumn.setCellValueFactory(cell -> votes(cell.getValue(), OutcomeLabel.CANCER_NEGATIVE));

        resultsTable.setRowFactory(table -> new TableRow<>() {
            @Override
            protected void updateItem(PredictionResult result, boolean empty) {
                super.updateItem(result, empty);
                getStyleClass().removeAll(POSITIVE_STYLE, ERROR_STYLE);
                if (!empty && result != null) {
                    if (!result.isValid()) {
                        getStyleClass().add(ERROR_STYLE);
                    } else if (result.getPredictedClass() == OutcomeLabel.CANCER_POSITIVE) {
                        getStyleClass().add(POSITIVE_STYLE);
                    }
                }
            }
        });
        resultsTable.getSelectionModel().selectedItemProperty()
                .addListener((observable, previous, selected) -> selectResult(selected));
    }

    /** Sort rank of a result: flagged for further evaluation, then no cancer flag, then errors. */
    private static int resultRank(PredictionResult result) {
        if (!result.isValid()) {
            return 2;
        }
        return result.getPredictedClass() == OutcomeLabel.CANCER_POSITIVE ? 0 : 1;
    }

    private static SimpleStringProperty votes(PredictionResult result, OutcomeLabel label) {
        return new SimpleStringProperty(result.isValid() ? String.valueOf(result.getVoteCounts().get(label)) : "");
    }

    /** The inputs of the prediction features in the form, in form order (excludes Patient_ID). */
    private List<Node> featureInputs() {
        List<Node> inputs = new ArrayList<>();
        for (Node node : recordForm.getChildren()) {
            if ((node instanceof TextField || node instanceof ComboBox<?>) && node.getId() != null
                    && node != patientIdField) {
                inputs.add(node);
            }
        }
        return inputs;
    }

    public void setController(ApplicationController controller) {
        this.controller = controller;
    }

    /**
     * Offers "Continue with previous model" and "Train new model" if a saved model exists,
     * otherwise only "Train new model" (SR-F1-L step 1).
     */
    public void showStartUsingModelOptions(boolean savedModelAvailable) {
        ButtonType continueButton = new ButtonType(CONTINUE_WITH_PREVIOUS_MODEL, ButtonBar.ButtonData.YES);
        ButtonType trainButton = new ButtonType(TRAIN_NEW_MODEL, ButtonBar.ButtonData.OK_DONE);

        Alert dialog = new Alert(Alert.AlertType.NONE);
        dialog.initOwner(getWindow());
        dialog.setTitle("Start");
        dialog.setHeaderText("How would you like to start?");
        if (savedModelAvailable) {
            dialog.setContentText("A previously trained model was found.");
            dialog.getButtonTypes().setAll(continueButton, trainButton);
        } else {
            dialog.setContentText("No saved model was found. Please train a new model.");
            dialog.getButtonTypes().setAll(trainButton);
        }
        styleDialog(dialog, savedModelAvailable ? continueButton : trainButton);

        Optional<ButtonType> choice = dialog.showAndWait();
        if (choice.isPresent() && choice.get() == continueButton) {
            requestLoadSavedModel();
        } else if (choice.isPresent() && choice.get() == trainButton) {
            chooseTrainingFile();
        }
    }

    /**
     * Asks the Controller to load the saved model. Loading runs in the background; the Controller
     * displays the outcome when it finishes.
     */
    public void requestLoadSavedModel() {
        runInBackground("Loading the previous model…", controller::loadSavedModel);
    }

    /**
     * Submits a training file. Training runs in the background; the Controller displays the
     * outcome when it finishes.
     */
    public void uploadTrainingData(File trainingFile) {
        runInBackground("Training with " + trainingFile.getName() + "…",
                () -> controller.uploadTrainingData(trainingFile));
    }

    /**
     * Submits one patient record for classification (SR-F1-P, Figure C2).
     */
    public void requestPrediction(PatientRecord record) {
        controller.requestPrediction(record);
    }

    /**
     * Submits a file of patient records for classification (SR-F1-P step 6). The file is
     * processed in the background; the results replace the contents of the results table.
     */
    public void requestBatchPrediction(File batchFile) {
        runInBackground("Classifying the records in " + batchFile.getName() + "…",
                () -> controller.requestBatchPrediction(batchFile));
    }

    /**
     * Records the classification result the user selected for review, or null for none.
     * A decision summary of the previously selected result is cleared, so it is never shown
     * for the wrong record.
     */
    public void selectResult(PredictionResult result) {
        this.selectedResult = result;
        summaryTable.getItems().clear();
        similarCasesTable.getItems().clear();
        featuresUsedLabel.setText("");
    }

    /**
     * Asks for the training records most similar to the selected record (SR-F3, Figure C5).
     *
     * @param featureNames the comparison features chosen by the user; empty for the default (BMI)
     */
    public void requestSimilarCases(PatientRecord record, List<String> featureNames) {
        requestedComparisonFeatures = List.copyOf(featureNames);
        controller.requestSimilarCases(record, featureNames);
    }

    /**
     * Shows the similar cases, closest first, and identifies the features used to calculate
     * similarity, including any chosen feature that was not usable. Safe to call from any thread.
     */
    public void displaySimilarCases(SimilarCaseResult similarCaseResult) {
        runOnUiThread(() -> {
            shownComparisonFeatures = similarCaseResult.featuresUsed;
            List<String> notUsed = new ArrayList<>(requestedComparisonFeatures);
            notUsed.removeAll(similarCaseResult.featuresUsed);
            String text = "Features used: " + String.join(", ", similarCaseResult.featuresUsed) + ".";
            if (!notUsed.isEmpty()) {
                text += " Not used: " + String.join(", ", notUsed) + " (every training record has the same value).";
            }
            featuresUsedLabel.setText(text);
            similarCasesTable.getItems().setAll(similarCaseResult.cases);
            similarCasesTable.scrollTo(0);
        });
    }

    /**
     * Asks for the decision summary of the selected result (SR-F2, Figure C4).
     */
    public void requestDecisionSummary() {
        controller.requestDecisionSummary();
    }

    /**
     * Shows the ranked features of a decision summary. Safe to call from any thread.
     */
    public void displayDecisionSummary(List<CheckedFeature> checkedFeatures) {
        runOnUiThread(() -> summaryTable.getItems().setAll(checkedFeatures));
    }

    public PredictionResult getSelectedResult() {
        return selectedResult;
    }

    /**
     * Adds a classified record to the results table and selects it (Figure C2:
     * "result becomes selectedResult"). Safe to call from any thread.
     */
    public void displayClassification(PredictionResult result) {
        runOnUiThread(() -> {
            originalPosition.put(result, results.size() + 1);
            results.add(result);
            resultsTable.getSelectionModel().select(result);
            resultsTable.scrollTo(result);
        });
    }

    /**
     * Replaces the results table with the results of an uploaded file, in the file's order.
     * Rows of invalid records show their error message. Safe to call from any thread.
     */
    public void displayBatchResults(List<PredictionResult> results) {
        runOnUiThread(() -> {
            resultsTable.getSelectionModel().clearSelection();
            originalPosition.clear();
            for (int i = 0; i < results.size(); i++) {
                originalPosition.put(results.get(i), i + 1);
            }
            this.results.setAll(results);
            resultsTable.scrollTo(0);
        });
    }

    /**
     * Shows a message in the message bar. Safe to call from any thread.
     */
    public void displayMessage(String message) {
        runOnUiThread(() -> messageLabel.setText(message));
    }

    // ----- Button handlers -----

    @FXML
    private void handleTrainNewModel() {
        chooseTrainingFile();
    }

    @FXML
    private void handleUploadPatientFile() {
        File file = chooseCsvFile("Choose a patient file");
        if (file == null) {
            displayMessage("No patient file was chosen.");
        } else {
            requestBatchPrediction(file);
        }
    }

    /**
     * Builds a patient record from the form; blank fields and "(not provided)" are missing values.
     * The form is kept, so the user can change a value and classify again.
     */
    @FXML
    private void handleClassify() {
        Map<String, String> values = new LinkedHashMap<>();
        for (Node input : featureInputs()) {
            String value;
            if (input instanceof TextField textField) {
                value = textField.getText();
            } else {
                Object choice = ((ComboBox<?>) input).getValue();
                value = (choice == null || NOT_PROVIDED.equals(choice)) ? "" : choice.toString();
            }
            values.put(input.getId(), value == null ? "" : value);
        }
        String patientId = patientIdField.getText() == null ? "" : patientIdField.getText().trim();
        requestPrediction(new PatientRecord(patientId.isEmpty() ? null : patientId, values, null));
    }

    @FXML
    private void handleClearForm() {
        patientIdField.clear();
        for (Node node : recordForm.getChildren()) {
            if (node instanceof TextField textField) {
                textField.clear();
            } else if (node instanceof ComboBox<?> comboBox) {
                @SuppressWarnings("unchecked")
                ComboBox<String> choices = (ComboBox<String>) comboBox;
                choices.setValue(NOT_PROVIDED);
            }
        }
    }

    @FXML
    private void handleDecisionSummary() {
        requestDecisionSummary();
    }

    /**
     * Takes the record of the selected result (Figure C5) and the checked comparison features,
     * in schema order, and requests similar cases.
     */
    @FXML
    private void handleFindSimilarCases() {
        PredictionResult result = getSelectedResult();
        if (result == null) {
            displayMessage("Please classify or select a patient record first.");
            return;
        }
        if (!result.isValid()) {
            displayMessage("The selected record could not be classified.");
            return;
        }
        List<String> featureNames = new ArrayList<>();
        for (Node node : comparisonFeaturePane.getChildren()) {
            if (node instanceof CheckBox checkBox && checkBox.isSelected()) {
                featureNames.add(checkBox.getText());
            }
        }
        requestSimilarCases(result.getRecord(), featureNames);
    }

    // ----- Helpers -----

    /**
     * Gives a dialog the same light glass look as the main window and highlights its main button.
     */
    private static void styleDialog(Alert dialog, ButtonType mainButton) {
        DialogPane pane = dialog.getDialogPane();
        pane.getStylesheets().add(ApplicationView.class.getResource("styles.css").toExternalForm());
        pane.getStyleClass().add("glass-dialog");
        pane.setMinWidth(560);
        Node button = pane.lookupButton(mainButton);
        if (button != null) {
            button.getStyleClass().add("accent");
        }
    }

    /**
     * Runs a long task on a background thread so the window stays responsive. While it runs, the
     * message bar shows the task with a spinning indicator, and training, uploading and
     * classifying are disabled.
     */
    private void runInBackground(String taskMessage, Runnable task) {
        setBusy(true);
        displayMessage(taskMessage);
        Thread worker = new Thread(() -> {
            try {
                task.run();
            } finally {
                Platform.runLater(() -> setBusy(false));
            }
        }, "background-task");
        worker.setDaemon(true);
        worker.start();
    }

    private void setBusy(boolean busy) {
        busyIndicator.setVisible(busy);
        trainButton.setDisable(busy);
        uploadPatientFileButton.setDisable(busy);
        classifyButton.setDisable(busy);
    }

    private static void runOnUiThread(Runnable action) {
        if (Platform.isFxApplicationThread()) {
            action.run();
        } else {
            Platform.runLater(action);
        }
    }

    /**
     * Lets the user choose a CSV training file, then submits it.
     */
    private void chooseTrainingFile() {
        File file = chooseCsvFile("Choose a training file");
        if (file == null) {
            displayMessage("No training file was chosen. Use \"Train new model…\" to train a model.");
        } else {
            uploadTrainingData(file);
        }
    }

    private File chooseCsvFile(String title) {
        FileChooser chooser = new FileChooser();
        chooser.setTitle(title);
        chooser.getExtensionFilters().add(new FileChooser.ExtensionFilter("CSV files", "*.csv"));
        File dataFolder = new File("data");
        if (dataFolder.isDirectory()) {
            chooser.setInitialDirectory(dataFolder);
        }
        return chooser.showOpenDialog(getWindow());
    }

    private Window getWindow() {
        return messageLabel.getScene() == null ? null : messageLabel.getScene().getWindow();
    }
}
