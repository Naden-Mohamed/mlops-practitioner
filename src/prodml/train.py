import pickle
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import BernoulliNB
from sklearn.linear_model import LogisticRegression
# from lightgbm import LGBMClassifier
# from xgboost import XGBClassifier

from prodml.config.config import get_settings
from prodml.data import Data
from prodml.features import FeaturePipeline

settings = get_settings()


class ModelTrainer:
    def run_training(self, data_path: str):
        data = Data(data_path=data_path)
        raw_df = data.data_load()

        pipeline = FeaturePipeline(raw_df)
        X_train_tfidf, X_test_tfidf, y_train_encoded, y_test_encoded = pipeline.full_pipeline()

        lr_model = LogisticRegression(max_iter=1000, class_weight='balanced')
        lr_model.fit(X_train_tfidf, y_train_encoded)


        y_pred = lr_model.predict(X_test_tfidf)

        print("Accuracy:", accuracy_score(y_test_encoded, y_pred))
        print(classification_report(y_test_encoded, y_pred))

        self.save_model(settings.linear_regression_model_path, pipeline, lr_model)
        # print(f"Train RMSE: {root_mean_squared_error(np.asarray(y), y_pred):.4f}")

        print("Exported pipeline and estimator state cleanly.")

    def save_model(self, model_name: str, pipeline: FeaturePipeline, model):
        with open(model_name, "wb") as f:
            pickle.dump((pipeline, model), f)


if __name__ == "__main__":
    settings = get_settings()
    model_trainer = ModelTrainer()
    model_trainer.run_training(settings.dataset_path)
