from src.bank_marketing_ml.exception import BankMarketingException
from src.bank_marketing_ml import logger
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import (
    StandardScaler,
    OneHotEncoder,
    MinMaxScaler,
    OrdinalEncoder,
    LabelEncoder,
)
from src.bank_marketing_ml.config.configuration import DataTransformationConfig
from src.bank_marketing_ml.utils.common import save_bin, save_arr

import pandas as pd
import numpy as np

import mlflow
import traceback
import sys


class DataTransformation:
    def __init__(self, config: DataTransformationConfig) -> None:
        self.config = config

    def gather_transformation_objs(self):
        """
        Builds and returns preprocessing pipelines for numerical
        and categorical features.
        """
        try:
            logger.info("Loading numerical and categorical columns..")
            num_columns = self.config.numerical_columns
            cat_columns = self.config.categorical_columns

            if self.config.TRANSFORMATION_PARAMS.scaler == "standard":
                scaler = StandardScaler()
            elif self.config.TRANSFORMATION_PARAMS.scaler == "minmax":
                scaler = MinMaxScaler()
            else:
                raise ValueError("Unsupported scaler")

            num_pipeline = Pipeline(
                steps=[
                    (
                        "imputer",
                        SimpleImputer(
                            strategy=self.config.TRANSFORMATION_PARAMS.num_imputer
                        ),
                    ),
                    ("scaler", scaler),
                ]
            )

            if self.config.TRANSFORMATION_PARAMS.encoder == "onehot":
                encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
            elif self.config.TRANSFORMATION_PARAMS.encoder == "ordinal":
                encoder = OrdinalEncoder(
                    handle_unknown="use_encoded_value", unknown_value=-1
                )
            else:
                raise ValueError("Unsupported encoder..")

            cat_pipeline = Pipeline(
                steps=[
                    (
                        "imputer",
                        SimpleImputer(
                            strategy=self.config.TRANSFORMATION_PARAMS.cat_imputer
                        ),
                    ),
                    ("encoder", encoder),
                ]
            )

            preprocessor = ColumnTransformer(
                [
                    ("num_pipeline", num_pipeline, num_columns),
                    ("cat_pipeline", cat_pipeline, cat_columns),
                ]
            )

            mlflow.log_params(dict(self.config.TRANSFORMATION_PARAMS))

            return preprocessor
        except Exception as e:
            logger.exception(
                "Exception occured while gathering transformation objects."
            )
            raise BankMarketingException(e, sys) from e

    def initiate_transformation(self):
        """
        Initiates the data transformation process for training and testing datasets.

        Loads the training and testing data from the artifacts directory, separates
        the features and target variables, and applies the preprocessing pipeline
        and label encoding to transform the data.

        Saves the transformed datasets and associated artifacts to the artifacts
        directory and logs the transformation artifacts using MLflow.

        Returns
        -------
        None
            Saves the transformed data and logs the artifacts without returning
            a value.
        """
        with mlflow.start_run(nested=True, run_name="Transforming Data"):
            try:
                logger.info(f"Loading the train and test dataset..")
                train_df = pd.read_csv(self.config.train_path)
                test_df = pd.read_csv(self.config.test_path)

                logger.info(
                    "Splitting features and target from train and test dataset.."
                )
                input_feature_train_df = train_df.drop(self.config.target, axis=1)
                input_target_train_df = train_df[self.config.target]

                input_feature_test_df = test_df.drop(self.config.target, axis=1)
                input_target_test_df = test_df[self.config.target]

                logger.info("Transforming target using Label Encoder..")
                le = LabelEncoder()
                input_target_train_df = le.fit_transform(input_target_train_df)
                input_target_test_df = le.transform(input_target_test_df)

                logger.info("Saving the transforming obj into the artifacts folder..")
                self.config.obj_path.mkdir(parents=True, exist_ok=True)
                save_bin(self.config.obj_path / "label_encoder.joblib", le)

                logger.info("Obtaining preprocessor object..")
                preprocessor_obj = self.gather_transformation_objs()
                input_feature_train_arr = preprocessor_obj.fit_transform(
                    input_feature_train_df
                )
                input_feature_test_arr = preprocessor_obj.transform(
                    input_feature_test_df
                )

                logger.info("Saving the preprocessor obj into the artifacts folder..")
                save_bin(self.config.obj_path / "preprocessor.joblib", preprocessor_obj)

                train_arr = np.c_[input_feature_train_arr, input_target_train_df]
                test_arr = np.c_[input_feature_test_arr, input_target_test_df]

                logger.info(
                    "Saving the train and test arr into the artifacts folder..."
                )
                self.config.arr_path.mkdir(parents=True, exist_ok=True)
                save_arr(self.config.arr_path / "train_arr.npy", train_arr)

                save_arr(self.config.arr_path / "test_arr.npy", test_arr)

                mlflow.log_artifacts(
                    str(self.config.arr_path / "train_arr.npy"),
                    artifact_path="transformed_arr",
                )

                mlflow.log_artifacts(
                    str(self.config.arr_path / "test_arr.npy"),
                    artifact_path="transformed_arr",
                )

                mlflow.set_tag(
                    "Transformation_Status",
                    "Pass" if train_arr.size > 0 and test_arr.size > 0 else "Fail",
                )

            except Exception as e:
                mlflow.log_text(
                    traceback.format_exc(), "data_transformation_traceback.txt"
                )
                logger.exception("Exception occured while transforming the data.")
                raise BankMarketingException(e, sys) from e
