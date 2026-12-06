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
     * The user chose a training file (SR-F1-T).
     */
    public void uploadTrainingData(File trainingFile) {
        view.displayMessage("Selected training file: " + trainingFile.getName()
                + ". Training will be available in a later stage.");
    }
}
