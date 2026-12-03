import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from prodml.config.config import get_settings

settings = get_settings()


class FeaturePipeline:
    def __init__(self, df: pd.DataFrame):
        self.X = df["processed_review"]
        self.y = df["sentiment_ensemble"]
        self.vectorizer = TfidfVectorizer(max_features=settings.max_features)
        self.label_encoder = LabelEncoder()

    def split_data(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        X_train, X_test, y_train, y_test = train_test_split(
            self.X,
            self.y,
            test_size=settings.test_size,
            stratify=self.y,
            random_state=settings.random_seed,
        )

        train_df = pd.DataFrame(
            {"processed_review": X_train, "sentiment_ensemble": y_train}
        )
        test_df = pd.DataFrame(
            {"processed_review": X_test, "sentiment_ensemble": y_test}
        )

        return train_df, test_df

    def handle_imbalance(self, train_df: pd.DataFrame, test_df: pd.DataFrame):
        df_majority = train_df[train_df.sentiment_ensemble == "positive"]
        df_minority = train_df[train_df.sentiment_ensemble != "positive"]

        df_minority_upsampled = df_minority.sample(
            n=len(df_majority), replace=True, random_state=42
        )

        train_upsampled = pd.concat([df_majority, df_minority_upsampled])

        X_train_balanced = train_upsampled["processed_review"]
        y_train_balanced = train_upsampled["sentiment_ensemble"]

        X_test = test_df["processed_review"]
        y_test = test_df["sentiment_ensemble"]

        return X_train_balanced, y_train_balanced, X_test, y_test

    def get_balanced_df_counts(self, y_train_balanced):
        y_df = pd.DataFrame(y_train_balanced)
        return y_df.value_counts()

    def feature_extraction(self, X_train_balanced, X_test):
        X_train_tfidf = self.vectorizer.fit_transform(X_train_balanced)
        X_test_tfidf = self.vectorizer.transform(X_test)
        return X_train_tfidf, X_test_tfidf

    def label_encoding(self, y_train_balanced, y_test):
        y_train_encoded = self.label_encoder.fit_transform(y_train_balanced)
        y_test_encoded = self.label_encoder.transform(y_test)
        return y_train_encoded, y_test_encoded

    def full_pipeline(self):
        train_df, test_df = self.split_data()
        X_train_balanced, y_train_balanced, X_test, y_test = self.handle_imbalance(
            train_df, test_df
        )
        get_balanced_df_counts = self.get_balanced_df_counts(y_train_balanced)
        print(get_balanced_df_counts)
        X_train_tfidf, X_test_tfidf = self.feature_extraction(X_train_balanced, X_test)
        y_train_encoded, y_test_encoded = self.label_encoding(y_train_balanced, y_test)
        return X_train_tfidf, X_test_tfidf, y_train_encoded, y_test_encoded
