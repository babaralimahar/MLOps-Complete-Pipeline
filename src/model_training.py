import os
import numpy as np
import pandas as pd
import pickle
import logging
from sklearn.ensemble import RandomForestClassifier

# Ensure logs directory exists
log_dir = 'logs'
os.makedirs(log_dir, exist_ok=True)

# logging configuration
logger = logging.getLogger('model_building')
logger.setLevel(logging.DEBUG)

console_handler = logging.StreamHandler()
console_handler.setLevel(logging.DEBUG)

log_file_path = os.path.join(log_dir, 'model_building.log')
file_handler = logging.FileHandler(log_file_path)
file_handler.setLevel(logging.DEBUG)

formatter = logging.Formatter(
    '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

console_handler.setFormatter(formatter)
file_handler.setFormatter(formatter)

logger.addHandler(console_handler)
logger.addHandler(file_handler)


def load_data(file_path: str) -> pd.DataFrame:
    try:
        df = pd.read_csv(file_path)
        logger.debug('Data loaded from %s with shape %s', file_path, df.shape)
        return df
    except Exception as e:
        logger.error('Error loading data: %s', e)
        raise


def train_model(X_train, y_train, n_estimators=100, random_state=42):
    try:
        logger.debug('Training RandomForest with %d estimators', n_estimators)

        model = RandomForestClassifier(
            n_estimators=n_estimators,
            random_state=random_state
        )

        model.fit(X_train, y_train)

        logger.debug('Model training completed')
        return model

    except Exception as e:
        logger.error('Training error: %s', e)
        raise


def save_model(model, file_path: str):
    try:
        os.makedirs(os.path.dirname(file_path), exist_ok=True)

        with open(file_path, 'wb') as f:
            pickle.dump(model, f)

        logger.debug('Model saved to %s', file_path)

    except Exception as e:
        logger.error('Save error: %s', e)
        raise


def main():
    try:
        # ❌ removed YAML dependency
        n_estimators = 100
        random_state = 42

        train_data = load_data('./data/processed/train_tfidf.csv')

        X_train = train_data.iloc[:, :-1].values
        y_train = train_data.iloc[:, -1].values

        model = train_model(
            X_train,
            y_train,
            n_estimators=n_estimators,
            random_state=random_state
        )

        save_model(model, 'models/model.pkl')

        logger.info('Model training completed successfully')

    except Exception as e:
        logger.error('Failed model building process: %s', e)
        print(f"Error: {e}")


if __name__ == '__main__':
    main()