from src.bank_marketing_ml.exception import BankMarketingException
from src.bank_marketing_ml import logger
from src.bank_marketing_ml.config.configuration import DataIngestionConfig
from src.bank_marketing_ml.config.mongodb_connection import MongoDBClinet
from src.bank_marketing_ml.utils.common import drop_columns

from sklearn.model_selection import train_test_split
import pandas as pd
import sys

import mlflow
import traceback


class DataIngestion:
    def __init__(self, config: DataIngestionConfig) -> None:
        self.config = config

    def gather_collection_data(self):
        """
        Connects to the specific database using the mongo client.
            - if connected:
                - fetches the specific collection documents and return the documents as list

        Raises:
            ValueError: if the collection name is not set / empty
        Return:
            data (list): collected collection documents as list
        """
        try:
            logger.info(f"Connecting to specific database: {self.config.database_name}")
            client = MongoDBClinet(database_name=self.config.database_name)

            if not self.config.collection_name:
                raise ValueError("Collection name must not be empty.")

            collection = client.database[self.config.collection_name]
            logger.info(f"Collecting collection data..")
            data = list(collection.find())

            if not data:
                raise ValueError(f"Collection: {self.config.collection_name} is empty!")

            return data

        except Exception as e:
            logger.exception(
                f"Exception occured while collecting the data from specific collection: {self.config.collection_name}"
            )
            raise BankMarketingException(e, sys) from e

    def initiate_ingestion(self):
        """
        Fetches the collected data as list. Splits the data into train and test split.
        Saves the resulting artifacts into the artifacts folder.

        Uses custom logger and mlflow to track the experiments and artifacts.

        Return:
            - tuple[DataFrame, DataFrame]: train and test dataset
        """
        with mlflow.start_run(nested=True, run_name="Ingesting Data"):
            try:
                logger.info(f"Loading the collected data...")
                data = self.gather_collection_data()

                logger.info("Creating the dataframe from the collected data..")
                df = pd.DataFrame(data)
                logger.info(
                    f"Shape of the raw dataframe; Raw: {df.shape[0]}, Columns: {df.shape[1]}"
                )
                logger.info("Saving the raw artifact into the artifacts folder...")
                self.config.feature_dir.parent.mkdir(parents=True, exist_ok=True)
                df.to_csv(self.config.feature_dir, index=False)

                logger.info(f"Dropping unwanted columns from the dataframe.")
                df = drop_columns(df, self.config.drop_columns)

                logger.info("Splitting the data into train and test...")
                train, test = train_test_split(
                    df,
                    test_size=self.config.INGESTION_PARAMS.test_size,
                    random_state=self.config.INGESTION_PARAMS.random_state,
                    stratify=df[self.config.target]
                    if self.config.INGESTION_PARAMS.stratify
                    else None,
                )

                logger.info(
                    f"Shape of the train dataframe; Raw: {train.shape[0]}, Columns: {train.shape[1]}"
                )
                logger.info(
                    f"Shape of the test dataframe; Raw: {test.shape[0]}, Columns: {test.shape[1]}"
                )

                logger.info(
                    "Saving the train and test artifacts into the artifacts folder..."
                )
                self.config.ingested_dir.mkdir(parents=True, exist_ok=True)
                train.to_csv(
                    self.config.ingested_dir / "train.csv", index=False, header=True
                )
                test.to_csv(
                    self.config.ingested_dir / "test.csv", index=False, header=True
                )

                mlflow.log_artifact(
                    str(self.config.ingested_dir / "train.csv"),
                    artifact_path="ingested_data",
                )

                mlflow.log_artifact(
                    str(self.config.ingested_dir / "test.csv"),
                    artifact_path="ingested_data",
                )

                mlflow.log_artifact(
                    str(self.config.feature_dir), artifact_path="feature_store"
                )

                mlflow.log_metrics(
                    {
                        "test_size": self.config.INGESTION_PARAMS.test_size,
                        "random_state": self.config.INGESTION_PARAMS.random_state,
                    }
                )

                mlflow.log_params(
                    {
                        "database_name": self.config.database_name,
                        "collection_name": self.config.collection_name,
                        "stratify": self.config.INGESTION_PARAMS.stratify,
                    }
                )

                mlflow.set_tag(
                    "INGESTION_STATUS",
                    "Pass" if not train.empty or not test.empty else "False",
                )

                return train, test

            except Exception as e:
                mlflow.log_text(traceback.format_exc(), "data_ingestion_traceback.txt")
                logger.exception(
                    f"Exception occured while ingesting the data from specific database: {self.config.database_name}"
                )
                raise BankMarketingException(e, sys) from e
