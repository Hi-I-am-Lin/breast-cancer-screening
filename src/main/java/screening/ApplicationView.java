package screening;

import java.io.File;
import java.util.Optional;

import javafx.application.Platform;
import javafx.fxml.FXML;
import javafx.scene.Node;
import javafx.scene.control.Alert;
import javafx.scene.control.Button;
import javafx.scene.control.ButtonBar;
import javafx.scene.control.ButtonType;
import javafx.scene.control.CheckBox;
import javafx.scene.control.ComboBox;
import javafx.scene.control.Label;
import javafx.scene.control.TextField;
import javafx.scene.layout.FlowPane;
import javafx.scene.layout.GridPane;
import javafx.stage.FileChooser;
import javafx.stage.Window;

/**
 * View component: captures user input and displays messages and results.
 * The layout is defined in main-view.fxml; this class is its FXML controller.
 *
 * Implemented so far: the start-up choice, training from a chosen file, and the message bar.
 * The other buttons show a placeholder message until their stage is implemented.
 */
public class ApplicationView {

    /** Shown in a drop-down list when the user does not provide a value. */
    private static final String NOT_PROVIDED = "(not provided)";

    private static final String CONTINUE_WITH_PREVIOUS_MODEL = "Continue with previous model";
    private static final String TRAIN_NEW_MODEL = "Train new model";

    private ApplicationController controller;

    @FXML private Button trainButton;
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
        for (Node node : recordForm.getChildren()) {
            if ((node instanceof TextField || node instanceof ComboBox<?>) && node.getId() != null) {
                comparisonFeaturePane.getChildren().add(new CheckBox(node.getId()));
            }
        }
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

        Optional<ButtonType> choice = dialog.showAndWait();
        if (choice.isPresent() && choice.get() == continueButton) {
            requestLoadSavedModel();
        } else if (choice.isPresent() && choice.get() == trainButton) {
            chooseTrainingFile();
        }
    }

    public void requestLoadSavedModel() {
        controller.loadSavedModel();
    }

    /**
     * Submits a training file. Training runs on a background thread so that the window stays
     * responsive; the Controller displays the outcome when it finishes.
     */
    public void uploadTrainingData(File trainingFile) {
        trainButton.setDisable(true);
        displayMessage("Training with " + trainingFile.getName() + "…");
        Thread training = new Thread(() -> {
            try {
                controller.uploadTrainingData(trainingFile);
            } finally {
                Platform.runLater(() -> trainButton.setDisable(false));
            }
        }, "training");
        training.setDaemon(true);
        training.start();
    }

    /**
     * Shows a message in the message bar. Safe to call from any thread.
     */
    public void displayMessage(String message) {
        if (Platform.isFxApplicationThread()) {
            messageLabel.setText(message);
        } else {
            Platform.runLater(() -> messageLabel.setText(message));
        }
    }

    // ----- Button handlers -----

    @FXML
    private void handleTrainNewModel() {
        chooseTrainingFile();
    }

    @FXML
    private void handleUploadPatientFile() {
        displayMessage("Uploading a patient file will be available in a later stage.");
    }

    @FXML
    private void handleClassify() {
        displayMessage("Classifying a patient record will be available in a later stage.");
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
        displayMessage("The decision summary will be available in a later stage.");
    }

    @FXML
    private void handleFindSimilarCases() {
        displayMessage("Similar-case retrieval will be available in a later stage.");
    }

    // ----- Helpers -----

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
