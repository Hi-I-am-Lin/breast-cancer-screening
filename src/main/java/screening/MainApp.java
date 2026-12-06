package screening;

import java.nio.file.Path;
import java.util.List;
import java.util.Map;

import javafx.application.Application;
import javafx.application.Platform;
import javafx.fxml.FXMLLoader;
import javafx.scene.Parent;
import javafx.scene.Scene;
import javafx.stage.Stage;

/**
 * Entry point of the application. Creates and shows the main window.
 */
public class MainApp extends Application {

    private static final String TITLE = "Breast Cancer Screening";
    private static final double WIDTH = 1200;
    private static final double HEIGHT = 750;

    /** The saved random forest model, in the folder the program is started from. */
    private static final Path MODEL_FILE = Path.of("model.dat");

    @Override
    public void start(Stage stage) throws Exception {
        // Load the window content from main-view.fxml (src/main/resources/screening/)
        FXMLLoader loader = new FXMLLoader(MainApp.class.getResource("main-view.fxml"));
        Parent root = loader.load();

        // Connect the MVC components (Figure A1): the View is the FXML controller,
        // the Controller links the View to the Model.
        ApplicationView view = loader.getController();
        // The schema's 19 prediction features are filled in a later stage; an empty schema for now.
        DatasetSchema schema = new DatasetSchema(List.of(), Map.of(), Map.of(), Map.of(), Map.of(),
                "Patient_ID", "Cancer", Map.of());
        TrainingDataset trainingDataset = new TrainingDataset(schema, MODEL_FILE);
        ApplicationController controller = new ApplicationController(view, trainingDataset);
        view.setController(controller);

        Scene scene = new Scene(root, WIDTH, HEIGHT);

        stage.setTitle(TITLE);
        stage.setMinWidth(640);
        stage.setMinHeight(400);
        stage.setScene(scene);
        stage.show();

        // Offer the start-up choice once the main window is visible (SR-F1-L step 1).
        Platform.runLater(controller::start);
    }

    public static void main(String[] args) {
        launch(args);
    }
}
