# Breast Cancer Screening and Clinical Review Support System

**Team #10**

A standalone Java desktop application that helps healthcare staff review patient records.
It trains a random forest of 99 decision trees on past patient records with known outcomes and
then, for a new patient record:

- **classifies** it as *"No Cancer Flag Detected"* or *"Further Medical Evaluation Recommended"* (UR-F1),
- shows a **decision summary**: the patient information the model checked most often (UR-F2),
- retrieves the **10 most similar past cases** with their known outcomes (UR-F3).

> This is a course prototype (CSCI 370). It supports staff review and does **not** replace
> clinical judgment. It does not connect to any hospital record system.

Authors: Mingquan Lin, William Lin, Jackie Lin

---

## Requirements

- **JDK 17 or later**. Check with `java -version`.
- No other installation is needed. Maven, JavaFX and all libraries are downloaded automatically
  by the Maven Wrapper the first time you build (an internet connection is needed once).

## Running the application

From the project folder:

| | Windows (PowerShell) | macOS / Linux |
|---|---|---|
| Start the application | `.\mvnw.cmd javafx:run` | `sh mvnw javafx:run` |

The first run takes a little longer while Maven and the libraries are downloaded.

### Quick tour

1. **Start-up choice** – if a saved model exists, choose *Continue with previous model*;
   otherwise choose *Train new model* and select a training file, e.g. `data/train.csv`.
   Training takes a few seconds; the message bar shows *Completed* when it is done.
2. **Classify a patient** – fill in the *New patient record* form (unknown values may be left
   blank) and press **Classify**, or press **Upload patient file…** to classify every record
   of a CSV file, e.g. `data/test.csv`.
3. **Review a result** – select a row in *Classification results*, then
   - **Decision summary** tab → *Decision summary*: the 3 features checked by the most trees;
   - **Similar cases** tab → choose comparison features (BMI if none) → *Find similar cases*.
4. Click the **Result** column header to list flagged records first; click it again to reverse
   the order, and a third time to return to the original order.

The trained model is saved to `model.dat` in the project folder and offered again at the next
start-up. This file is not committed to the repository.

## Running the tests

| | Windows (PowerShell) | macOS / Linux |
|---|---|---|
| All tests | `.\mvnw.cmd test` | `sh mvnw test` |
| Acceptance tests only (UR-N1 to UR-N3) | `.\mvnw.cmd test -Dtest=AcceptanceTest` | `sh mvnw test -Dtest=AcceptanceTest` |

The acceptance tests train on `data/train.csv`, evaluate on `data/test.csv`, and check:

| Requirement | Criterion |
|---|---|
| UR-N1 Prediction response time | every one of 100 records classified through the user interface within 2 seconds |
| UR-N2 Training time | five trainings of 99 trees on 8,000 records, each within 5 minutes |
| UR-N3 Accuracy | at least 90% of the 2,000 test records classified correctly |

The measurements are printed and saved to `target/acceptance-test-report.txt`.

## Data

The data come from the
[Breast Cancer Prediction Dataset (10,000 patients)](https://www.kaggle.com/datasets/mobeenfatimah/breast-cancer-prediction-dataset-10000-patient)
on Kaggle.

| File | Content |
|---|---|
| `data/breast_cancer_prediction.csv` | The full dataset: 10,000 records, 23 columns |
| `data/data_dictionary.csv` | Description of the columns |
| `data/train.csv` | Training set: 8,000 records (6,454 no cancer, 1,546 cancer) |
| `data/test.csv` | Separate test set: 2,000 records (1,613 no cancer, 387 cancer), never used for training |

The training and test sets were made once with a stratified 80/20 split on the `Cancer` column
using a fixed random seed (370), so they can be reproduced (on macOS / Linux use `sh mvnw`
instead of `.\mvnw.cmd`):

```
.\mvnw.cmd test-compile
java -cp target/test-classes screening.DatasetSplitter
```

The model uses 19 prediction features. `Patient_ID` identifies a record, `Cancer` is the known
outcome (1 = cancer), and `Biopsy_Result` and `Cancer_Stage` are excluded because they record the
diagnosis itself. A training or patient file must contain all 19 feature columns; a training file
also needs the `Cancer` column. Missing values are allowed and are replaced by the training median
(numerical features) or the most frequent category (categorical features).

## Project structure

The application follows the Model–View–Controller design of the system specification.
The classifier and application code are in `code/`, and the tests are in `tests/`.

```
code/java/screening/
├── MainApp.java                 entry point; dataset schema; connects View, Controller and Model
├── ApplicationView.java         View: main window, form, tables, messages
├── ApplicationController.java   Controller: passes each request to the Model and the result back
├── TrainingDataset.java         Model: reads and validates data, trains, saves/loads the model,
│                                similar-case retrieval; the only class holding the training records
├── RandomForest.java            Model: 99 trees, voting, decision summary
├── DecisionTree.java            Model: one tree (Gini impurity, best split, classification)
├── PatientRecord.java           Model: one patient's values, validation and encoding
├── PredictionResult.java        Model: a classification result or an error message
└── DatasetSchema, CheckedFeature, SimilarCase, SimilarCaseResult, Split,
    OutcomeLabel, FeatureType    data types
code/resources/screening/
├── main-view.fxml               window layout
└── styles.css                   appearance
tests/java/screening/
├── DecisionTreeTest.java        unit tests DT-1 to DT-5
├── PatientRecordTest.java       unit tests PA-1 and PA-2
├── RandomForestTest.java        unit tests RF-1 and RF-2
├── TrainingDatasetTest.java     unit tests TR-1 to TR-3
├── AcceptanceTest.java          acceptance tests UR-N1 to UR-N3
└── DatasetSplitter.java         tool that splits the dataset into train.csv and test.csv
```

## Libraries

| Library | Role |
|---|---|
| [JavaFX 21](https://openjfx.io/) | Graphical user interface |
| [AtlantaFX 2.0.1](https://github.com/mkpaz/atlantafx) | Cupertino Light theme for the controls |
| [JUnit 5](https://junit.org/junit5/) | Tests |
| [Apache Maven 3.9](https://maven.apache.org/) (Maven Wrapper) | Build, dependencies, running the application and tests |

The random forest, the decision trees, preprocessing, the decision summary and similar-case
retrieval are implemented in this project without machine-learning libraries.
