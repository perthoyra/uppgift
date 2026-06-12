import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import joblib

from pathlib import Path
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

# Some constants so we can find our directories where files are stored.
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUTS_DIR = BASE_DIR / "outputs"
MODELS_DIR = BASE_DIR / "models"

# Create any missing directories, just to make sure they do exist if / when  we need them
MODELS_DIR.mkdir(exist_ok=True)
OUTPUTS_DIR.mkdir(exist_ok=True)

# FEATURE_COLUMNS = ["Year","Daily_Water_Usage_Gallons","Daily_Electricity_Usage_MWh"]
FEATURE_COLUMNS = ["Year","Daily_Electricity_Usage_MWh"]
TARGET_COLUMN = "PUE" # "WUE_L_per_kWh" #"PUE"

# Read the data from the supplied file, data has be stored in
# the form of a csv file and it has be stored in the /data folder
# The result of the import is a Pandas dataframe object
def load_data(filename: str) -> pd.DataFrame:
    fullpath = DATA_DIR / filename
    raw_data = pd.read_csv(fullpath)
    return raw_data

# Parse the supplied dataframe and then print out a preview
# of the data in a tabular format and list the Features ( column headers )
# and some other stats like dimensions ( shape )
def inspect_data(df: pd.DataFrame) -> None:

    print("\n--- Datset Info ---")
    print(df.info())

    print("\n--- Data preview ---")
    print(df.head())

    print("\n--- Columns ---")
    print(df.columns.tolist())

    print("\n--- Shape ---")
    print(df.shape)

def clean_data(df: pd.DataFrame) -> None:
    # Validation of data, numbers, dates etc

    # the amount of data should allow us to drop any rows which
    # has a null value without affecting the end result
    df.dropna(inplace = True)

    # Check for any duplicate rows and drop those found
    df.drop_duplicates(inplace = True)

    # These validation are not necessary since the data is good enough in this case.
    # handle  invalid format
    # check invalid values

    # Not sure how to handle this, looks like bad data in the dataset
    # due to encoding issues from the data creation, it does not raise
    # an error due to being a valid string value
    # Country
    # Chome−8−16 大阪証券取引所ビル <- Could be Japanese?
    # this column is not included due to not being necessary for the end result

def display_preview_data(df : pd.DataFrame, save_image: bool):

    # Create the chart object and set the dataset to use
    fig, ax = plt.subplots(figsize=(20, 10), dpi=96)
    ax.set_ylabel("Water Usage Effectiveness")
    sns.lineplot(data = df, x="Year", y=TARGET_COLUMN, ax=ax )

    # set the layout, we use tight to save some space
    fig.tight_layout()

    if save_image:
        # set the save path
        preview_file_path = OUTPUTS_DIR / "preview_pue_line.png"

        # save the image
        plt.savefig(preview_file_path)

    plt.show()

    # Do not forget to close the image file, makes sure we
    # don't have open file handles in the filesystem
    plt.close(fig)

def train_model(df: pd.DataFrame):
    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25, # the percentage of the data we want to reserve as test data, ie. 25%
        random_state=42
    )

    print("\n--- Training results ---")
    print(f"Number of training rows: {len(X_train)}")
    print(f"Number of test rows: {len(X_test)}")

    # Linear Regression tries to learn a straight-line relationship between inputs and output.
    model = LinearRegression()

    # Have the model learn a data pattern from the training data
    model.fit(X_train, y_train)

    return model, X_test, y_test

def predict_results(model: LinearRegression, x_test, y_test):
    # `predict` means that the model uses the pattern it has learned from the input data.
    predictions = model.predict(x_test)

    # Add all the data to the same dataset, this makes it easier to
    # display all values and then compare them as text values
    results_df = x_test.copy()
    results_df["actual_pue"] = y_test.values
    results_df["predicted_pue"] = predictions.round(1)
    results_df["difference"] = (
            results_df["predicted_pue"] - results_df["actual_pue"]
    ).round(1)

    print("\n--- Predictions vs actual values ---")
    print(results_df)

    return results_df

def save_prediction_data(df : pd.DataFrame, model: LinearRegression):
    # Save the prediction table so it can be inspected later.
    df.to_csv(OUTPUTS_DIR / "pue_prediction.csv", index=False)

    # Save the trained model so it can be re-used without the need to train it again
    joblib.dump(model, MODELS_DIR / "pue_prediction_model.joblib")





# this will run if this file is main()
def run():
    # preview and prepare the dataset
    input_data = load_data("data_center_hybrid.csv")
    inspect_data(input_data)
    clean_data(input_data)
    display_preview_data(input_data, True)

    # train and make a prediction
    trained_model,x_test,y_test = train_model(input_data)
    results_df = predict_results(trained_model, x_test, y_test)
    save_prediction_data(results_df, trained_model)

# program entry point
# executes the function run() if this is run as the main.py
if __name__ == "__main__":
    run()