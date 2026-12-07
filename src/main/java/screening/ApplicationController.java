package screening;

import java.io.File;

/**
 * Controller component: receives each request from the View, calls the Model,
 * and passes the result or an error message back to the View.
 *
 * Implemented so far: the start-up choice, loading the saved model, and training.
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
}
