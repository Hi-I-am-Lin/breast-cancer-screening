package screening;

import javafx.application.Application;
import javafx.fxml.FXMLLoader;
import javafx.scene.Parent;
import javafx.scene.Scene;
import javafx.stage.Stage;

/**
 * Entry point of the application. Creates and shows the main window.
 */
public class MainApp extends Application {

    private static final String TITLE = "Breast Cancer Screening";
    private static final double WIDTH = 900;
    private static final double HEIGHT = 600;

    @Override
    public void start(Stage stage) throws Exception {
        // Load the window content from main-view.fxml (src/main/resources/screening/)
        FXMLLoader loader = new FXMLLoader(MainApp.class.getResource("main-view.fxml"));
        Parent root = loader.load();

        Scene scene = new Scene(root, WIDTH, HEIGHT);

        stage.setTitle(TITLE);
        stage.setMinWidth(640);
        stage.setMinHeight(400);
        stage.setScene(scene);
        stage.show();
    }

    public static void main(String[] args) {
        launch(args);
    }
}
