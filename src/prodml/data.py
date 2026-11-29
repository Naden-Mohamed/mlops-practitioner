import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

class Data:
    def __init__(self, data_path: str) -> None:
        self.dataset_path = data_path

    def data_load(self) -> pd.DataFrame:
        df = pd.read_csv(self.dataset_path)
        return df

    def get_data_info(self, df: pd.DataFrame) -> dict:
        return {
            "dataset info": df.info(),
            "dataset size": df.size,
            "dataset columns": df.columns,
            "Missing values in each column:": df.isnull().sum(),

        }

    def visulaizing_sentiment_counts(self, df: pd.DataFrame):
        sentiment_counts = df['sentiment_ensemble'].value_counts()
        plt.figure(figsize=(8, 4))
        plt.pie(sentiment_counts, labels=sentiment_counts.index.astype(str).tolist(), autopct='%1.1f%%',
                startangle=140, colors=sns.color_palette('pastel'))
        plt.title('Distribution of Review Sentiments', fontsize=16)
        plt.axis('equal')  # Equal aspect ratio ensures that pie is drawn as a circle
        plt.show()