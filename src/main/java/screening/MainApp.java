package screening;

import java.nio.file.Path;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import atlantafx.base.theme.CupertinoLight;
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
    private static final double WIDTH = 1500;
    private static final double HEIGHT = 850;

    /** The saved random forest model, in the folder the program is started from. */
    private static final Path MODEL_FILE = Path.of("model.dat");

    @Override
    public void start(Stage stage) throws Exception {
        // Apple-style base theme for all controls (AtlantaFX Cupertino Light); styles.css adds the glass look.
        Application.setUserAgentStylesheet(new CupertinoLight().getUserAgentStylesheet());

        // Load the window content from main-view.fxml (src/main/resources/screening/)
        FXMLLoader loader = new FXMLLoader(MainApp.class.getResource("main-view.fxml"));
        Parent root = loader.load();

        // Connect the MVC components (Figure A1): the View is the FXML controller,
        // the Controller links the View to the Model.
        ApplicationView view = loader.getController();
        TrainingDataset trainingDataset = new TrainingDataset(createSchema(), MODEL_FILE);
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

    /**
     * The dataset schema of the Breast Cancer Prediction Dataset: the 19 prediction features in
     * their fixed order (Patient_ID, Cancer, Biopsy_Result and Cancer_Stage are excluded), their
     * types, valid ranges, fixed category orders and encodings, and the outcome label meanings.
     */
    private static DatasetSchema createSchema() {
        List<String> featureOrder = List.of(
                "Age", "Gender", "BMI", "Family_History", "Smoking", "Alcohol_Consumption",
                "Physical_Activity", "Hormone_Therapy", "Menopause_Status", "Genetic_Mutation",
                "Tumor_Size_cm", "Lymph_Node_Involvement", "Mammogram_Result", "Blood_Pressure",
                "Cholesterol", "Diabetes", "Exercise_Days_Per_Week", "Breastfeeding_History",
                "Annual_Income_USD");

        // Valid ranges of the non-binary numerical features (inclusive).
        Map<String, double[]> numericalBounds = new LinkedHashMap<>();
        numericalBounds.put("Age", new double[] {0, 120});
        numericalBounds.put("BMI", new double[] {10, 80});
        numericalBounds.put("Tumor_Size_cm", new double[] {0, 20});
        numericalBounds.put("Blood_Pressure", new double[] {50, 250});
        numericalBounds.put("Cholesterol", new double[] {50, 500});
        numericalBounds.put("Exercise_Days_Per_Week", new double[] {0, 7});
        numericalBounds.put("Annual_Income_USD", new double[] {0, Double.POSITIVE_INFINITY});

        // Fixed category order of the binary and categorical features; a category's position is its encoding.
        Map<String, List<String>> categoryOrder = new LinkedHashMap<>();
        for (String feature : List.of("Family_History", "Smoking", "Alcohol_Consumption", "Hormone_Therapy",
                "Lymph_Node_Involvement", "Diabetes")) {
            categoryOrder.put(feature, List.of("No", "Yes"));
        }
        categoryOrder.put("Gender", List.of("Female", "Male"));
        categoryOrder.put("Menopause_Status", List.of("Pre", "Post"));
        categoryOrder.put("Genetic_Mutation", List.of("Negative", "Positive"));
        categoryOrder.put("Physical_Activity", List.of("Low", "Moderate", "High"));
        categoryOrder.put("Mammogram_Result", List.of("Normal", "Suspicious", "Abnormal"));
        categoryOrder.put("Breastfeeding_History", List.of("Yes", "No", "Not Applicable"));

        Map<String, FeatureType> featureTypes = new LinkedHashMap<>();
        Map<String, Map<String, Integer>> encodingRules = new LinkedHashMap<>();
        for (String feature : featureOrder) {
            List<String> categories = categoryOrder.get(feature);
            if (categories == null) {
                featureTypes.put(feature, FeatureType.NON_BINARY_NUMERICAL);
                continue;
            }
            featureTypes.put(feature, categories.size() == 2 ? FeatureType.BINARY : FeatureType.CATEGORICAL);
            Map<String, Integer> codes = new LinkedHashMap<>();
            for (int i = 0; i < categories.size(); i++) {
                codes.put(categories.get(i), i);
            }
            encodingRules.put(feature, codes);
        }

        return new DatasetSchema(featureOrder, featureTypes, numericalBounds, categoryOrder, encodingRules,
                "Patient_ID", "Cancer",
                Map.of("1", OutcomeLabel.CANCER_POSITIVE, "0", OutcomeLabel.CANCER_NEGATIVE));
    }

    public static void main(String[] args) {
        launch(args);
    }
}
