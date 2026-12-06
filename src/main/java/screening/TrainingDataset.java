package screening;

import java.nio.file.Files;
import java.nio.file.Path;

/**
 * Model component: holds the training records and the trained random forest, and is the only
 * class that reads and stores the full training set.
 *
 * Stage 1 implements only what the start-up choice needs (SR-F1-L step 1).
 */
public class TrainingDataset {

    private final DatasetSchema schema;
    private final Path modelFile;

    public TrainingDataset(DatasetSchema schema, Path modelFile) {
        this.schema = schema;
        this.modelFile = modelFile;
    }

    /**
     * Checks whether a saved model file exists (SR-F1-L step 1).
     */
    public boolean hasSavedModel() {
        return Files.isRegularFile(modelFile);
    }
}
