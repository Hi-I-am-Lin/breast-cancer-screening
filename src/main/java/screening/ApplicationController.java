package screening;

import java.io.File;

/**
 * Controller component: receives each request from the View, calls the Model,
 * and passes the result or an error message back to the View.
 *
 * Stage 1 implements the start-up choice. Loading and training are placeholders
 * that will be completed in later stages.
 */
public class ApplicationController {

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
     * The user chose "Continue with previous model" (SR-F1-L step 3).
     */
    public void loadSavedModel() {
        view.displayMessage("Loading the previous model will be available in a later stage.");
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
            view.displayMessage(e.getMessage());
        } catch (RuntimeException e) {
            view.displayMessage("Training stopped because of an unexpected error: " + e);
        }
    }
}
