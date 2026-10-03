import joblib
import pandas as pd

from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score


class ModelTrainer:

    def __init__(self, dataset_path):

        self.dataset_path = Path(dataset_path)

    def train(self):

        data = pd.read_csv(self.dataset_path)

        # -------------------------------
        # ADHD
        # -------------------------------

        X = data[[
            "distance",
            "average_speed",
            "current_speed",
            "acceleration",
            "direction_changes",
            "idle_duration",
            "standing_frames",
            "walking_frames",
            "running_frames",
            "sitting_frames",
            "wandering",
            "fall",
            "lying_duration",
        ]]

        # Temporary target

        y_adhd = data["adhd_label"]

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y_adhd,
            test_size=0.2,
            random_state=42,
        )

        adhd_model = RandomForestClassifier(
            n_estimators=200,
            random_state=42,
        )

        adhd_model.fit(
            X_train,
            y_train,
        )

        prediction = adhd_model.predict(
            X_test
        )

        print(
            "ADHD Accuracy:",
            accuracy_score(
                y_test,
                prediction,
            ),
        )

        # -------------------------------
        # Autism
        # -------------------------------

        y_autism = data["autism_label"]

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y_autism,
            test_size=0.2,
            random_state=42,
        )

        autism_model = RandomForestClassifier(
            n_estimators=200,
            random_state=42,
        )

        autism_model.fit(
            X_train,
            y_train,
        )

        prediction = autism_model.predict(
            X_test
        )

        print(
            "Autism Accuracy:",
            accuracy_score(
                y_test,
                prediction,
            ),
        )

        Path("models").mkdir(
            exist_ok=True
        )

        joblib.dump(
            adhd_model,
            "models/adhd_model.pkl",
        )

        joblib.dump(
            autism_model,
            "models/autism_model.pkl",
        )

        print()

        print("Models saved successfully.")