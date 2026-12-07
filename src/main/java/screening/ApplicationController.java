package screening;

import java.io.File;
import java.util.List;

/**
 * Controller component: receives each request from the View, calls the Model,
 * and passes the result or an error message back to the View.
 *
 * Implemented so far: the start-up choice, loading the saved model, training, and prediction.
 */
public class ApplicationController {

    private static final String NO_MODEL_MESSAGE =
            "No trained model is available. Please train a new model or continue with the previous model.";

    private final ApplicationView view;
    private final TrainingDataset trainingDataset;

    public ApplicationController(ApplicationView view, TrainingDataset trainingDataset) {
        this.view = view;
        this.trainingDataset = trainingDataset;
    }

    /**
     * Called when the application starts. Offers "Continue with previous model" only if a
     * saved model file exists (SR-F1-L step 1, Figure C3).
     */
    public void start() {
        boolean savedModelAvailable = trainingDataset.hasSavedModel();
        view.showStartUsingModelOptions(savedModelAvailable);
    }

    /**
     * The user chose "Continue with previous model" (SR-F1-L steps 3-5, Figure C3).
     * Loading can take a moment, so the View calls this method off the user-interface thread.
     */
    public void loadSavedModel() {
        try {
            trainingDataset.loadSavedModel();
            view.displayMessage("Previous model loaded.");
        } catch (IllegalStateException e) {
            view.displayMessage("The saved model could not be loaded. Please train a new model.");
        }
    }

    /**
     * Classifies one patient record entered by the user (SR-F1-P, Figure C2). Displays the result,
     * or a message if no model is available or the record is invalid.
     */
    public void requestPrediction(PatientRecord record) {
        RandomForest forest = trainingDataset.getForest();
        if (forest == null) {
            view.displayMessage(NO_MODEL_MESSAGE);
            return;
        }
        long start = System.nanoTime();
        try {
            PredictionResult result = forest.predict(record);
            view.displayClassification(result);
            double milliseconds = (System.nanoTime() - start) / 1e6;
            int positive = result.getVoteCounts().get(OutcomeLabel.CANCER_POSITIVE);
            int negative = result.getVoteCounts().get(OutcomeLabel.CANCER_NEGATIVE);
            String patient = isBlank(record.getRecordId()) ? "Patient" : "Patient " + record.getRecordId();
            view.displayMessage(String.format("%s: %s (%d votes: %d positive, %d negative). Response time: %.1f ms.",
                    patient, result.getMessage(), positive + negative, positive, negative, milliseconds));
        } catch (IllegalArgumentException e) {
            view.displayMessage(e.getMessage());
        }
    }

    /**
     * Classifies every record of an uploaded patient file in its original order (SR-F1-P step 6).
     * A file that lacks required columns is rejected and no record is classified.
     * The View calls this method off the user-interface thread.
     */
    public void requestBatchPrediction(File batchFile) {
        RandomForest forest = trainingDataset.getForest();
        if (forest == null) {
            view.displayMessage(NO_MODEL_MESSAGE);
            return;
        }
        long start = System.nanoTime();
        try {
            List<PatientRecord> records = trainingDataset.readBatch(batchFile);
            if (records.isEmpty()) {
                view.displayMessage("The file " + batchFile.getName() + " contains no patient records.");
                return;
            }
            List<PredictionResult> results = forest.predictBatch(records);
            view.displayBatchResults(results);
            double milliseconds = (System.nanoTime() - start) / 1e6;
            long errors = results.stream().filter(result -> !result.isValid()).count();
            view.displayMessage(String.format("%,d records classified (%d with errors). Response time: %.0f ms.",
                    results.size(), errors, milliseconds));
        } catch (IllegalArgumentException e) {
            view.displayMessage(e.getMessage());
        }
    }

    /**
     * The user chose a training file (SR-F1-T, Figure C1). Trains the random forest and displays
     * "Completed" with a short summary and the training time, or the reason training stopped.
     * Training can take a few seconds, so the View calls this method off the user-interface thread.
     */
    public void uploadTrainingData(File trainingFile) {
        long start = System.nanoTime();
        try {
            String summary = trainingDataset.train(trainingFile);
            double seconds = (System.nanoTime() - start) / 1e9;
            view.displayMessage(String.format("Completed. %s Training time: %.1f s.", summary, seconds));
        } catch (IllegalArgumentException e) {
            view.displayMessage(e.getMessage()); // training stopped: invalid training data
        } catch (IllegalStateException e) {
            view.displayMessage(e.getMessage()); // trained, but the model could not be saved
        } catch (RuntimeException e) {
            view.displayMessage("Training stopped because of an unexpected error: " + e);
        }
    }

    private static boolean isBlank(String text) {
        return text == null || text.isBlank();
    }
}
