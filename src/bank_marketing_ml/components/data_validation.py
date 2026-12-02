from src.bank_marketing_ml.exception import BankMarketingException
from src.bank_marketing_ml import logger
from src.bank_marketing_ml.config.configuration import DataValidationConfig
from evidently import Report
from evidently.presets import DataDriftPreset, DataSummaryPreset
from src.bank_marketing_ml.utils.common import save_json

import mlflow
import traceback

import pandas as pd
import sys


class DataValidation:
    def __init__(self, config: DataValidationConfig) -> None:
        self.config = config

    def gather_drift_report(self):
        """
        Fetches reference and current dataset for drift analysis.
        Saves the drift report into the artifacts folder.

        Uses custom logger and mlflow to track experiments.

        Raises:
            ValueError: dataset is empty / dtype mismatch / column mismatch
            BankMarketingException: if error occured getting the drift status

        Return:
            - drift status
        """
        try:
            logger.info(
                "Fetching the reference and current dataset for drift analysis..."
            )
            reference_df = pd.read_csv(self.config.reference_path)
            current_df = pd.read_csv(self.config.current_path)

            if reference_df.empty or current_df.empty:
                raise ValueError(f"Reference or Current datasets must not be empty.")

            if set(reference_df.columns) != set(current_df.columns):
                raise ValueError(
                    f"Reference columns: {sorted(reference_df.columns)} not equals Current columns: {sorted(current_df.columns)}"
                )

            numerical_columns = self.config.VALIDATION_SCHEMA.numerical_columns
            categorical_columns = self.config.VALIDATION_SCHEMA.categorical_columns

            for column in set(numerical_columns) | set(categorical_columns):
                if reference_df[column].dtype != current_df[column].dtype:
                    ValueError(
                        f"Column: {column} dtype mismatch "
                        f"reference dtype: {reference_df[column].dtype} "
                        f"current dtype: {current_df[column].dtype}"
                    )

            logger.info(f"Getting the drift report...")
            report = Report(
                metrics=[
                    DataDriftPreset(drift_share=self.config.drift_share_threshold),
                    DataSummaryPreset(),
                ]
            )

            drift_report = report.run(
                reference_data=reference_df, current_data=current_df
            )
            logger.info(f"Saving the drift report into the artifacts folder...")
            self.config.drift_path.mkdir(parents=True, exist_ok=True)
            drift_report.save_html(str(self.config.drift_path / "drift_report.html"))

            logger.info("Fetching the drift status..")
            result = drift_report.dict()
            drift_status = self._extract_drift_status(result)
            logger.info(f"Saving the drift status into the artifacts folder..")
            save_json(self.config.drift_path/"drift_status.json", drift_status)
            mlflow.log_metric("drift_share", drift_status["drift_share"])
            mlflow.log_param("drift_detected", drift_status["drift_detected"])
            mlflow.log_artifact(
                str(self.config.drift_path / "drift_report.html"),
                artifact_path="drift_report",
            )

            return drift_status

        except Exception as e:
            logger.exception("Exception occured while getting the drift status.")
            raise BankMarketingException(e, sys) from e

    def _extract_drift_status(self, result: dict):
        for metric in result["metrics"]:
            share = metric["value"]["share"]
            count = metric["value"]["count"]
            return {
                "drift_detected": share >= self.config.drift_share_threshold,
                "drift_share": share,
                "drifted_columns": count,
                "drift_share_threshold": self.config.drift_share_threshold,
            }

        raise ValueError("DriftedColumnsCount metric not found in the report.")

    def initiate_validation(self):
        """
        Loads train and test dataset for data validation.
        Validates data against Validation Schema.

        Uses custom logger and mlflow to track experiments and errors.
        """
        with mlflow.start_run(nested=True, run_name="Validating Data"):
            try:
                logger.info("Loading the train and test dataset for validation..")
                train = pd.read_csv(self.config.reference_path)
                test = pd.read_csv(self.config.current_path)

                dataframes = {"train": train, "test": test}

                expected_columns = set(self.config.VALIDATION_SCHEMA.COLUMNS.keys())
                missing_rate = self.config.missing_rate

                errors = {}
                report = {}

                for dataframe_name, dataframe in dataframes.items():
                    dataframe_errors = []

                    if dataframe.empty:
                        dataframe_errors.append(f"{dataframe_name} must not be empty.")

                    if not dataframe.columns.is_unique:
                        duplicates = dataframe.columns[
                            dataframe.columns.duplicated()
                        ].to_list()

                        dataframe_errors.append(
                            f"{dataframe_name} has duplicate columns: {sorted(duplicates)}"
                        )

                    actual_columns = set(dataframe.columns)
                    missing_columns = expected_columns - actual_columns
                    extra_columns = actual_columns - expected_columns

                    if missing_columns:
                        dataframe_errors.append(
                            f"{dataframe_name} has missing columns: {sorted(missing_columns)}"
                        )

                    if extra_columns:
                        dataframe_errors.append(
                            f"{dataframe_name} has extra columns: {sorted(extra_columns)}"
                        )

                    numerical_columns = self.config.VALIDATION_SCHEMA.numerical_columns
                    
                    categorical_columns = self.config.VALIDATION_SCHEMA.categorical_columns

                    for column in set(numerical_columns) | set(categorical_columns):
                        expected_dtype = self.config.VALIDATION_SCHEMA.COLUMNS[column]
                        dataframe_column = dataframe[column]

                        if not isinstance(dataframe_column, pd.Series):
                            continue

                        actual_dtype = dataframe_column.dtype
                        if expected_dtype == "str":
                            dtype_matches = pd.api.types.is_string_dtype(
                                actual_dtype
                            ) or pd.api.types.is_object_dtype(actual_dtype)
                        else:
                            dtype_matches = actual_dtype == pd.api.types.pandas_dtype(
                                expected_dtype
                            )

                        if not dtype_matches:
                            dataframe_errors.append(
                                f"Column: {column} mismatch "
                                f"expected dtype: {expected_dtype}"
                                f"got dtype: {actual_dtype}"
                            )

                    dataframe_missing_rate = dataframe.isna().mean()
                    exceeded_rates = dataframe_missing_rate[
                        dataframe_missing_rate > missing_rate
                    ]

                    for column, rate in exceeded_rates.items():
                        dataframe_errors.append(
                            f"Column: {column} exceeded missing rate: "
                            f"expected missing rate: <={missing_rate} "
                            f"got: {rate:.2%}"
                        )

                    if dataframe_errors:
                        errors[dataframe_name] = dataframe_errors

                VALIDATION_STATUS = not errors

                for dataframe_name in dataframes:
                    report[dataframe_name] = {
                        "validation_status": dataframe_name not in errors,
                        "errors": errors.get(dataframe_name, []),
                    }

                drift_status = self.gather_drift_report()
                logger.info("Saving the validation report into the artifacts folder...")
                self.config.STATUS_FILE.parent.mkdir(parents=True, exist_ok=True)

                validation_report = {
                    "Validation_Status": VALIDATION_STATUS,
                    "drift_status": drift_status,
                    "schema": report,
                }

                save_json(self.config.STATUS_FILE, validation_report)

                mlflow.log_artifact(
                    str(self.config.STATUS_FILE), artifact_path="Validation_Status"
                )

                mlflow.set_tag("Validation_Status", "Pass" if not errors else "Fail")

                mlflow.log_param("missing_rate", self.config.missing_rate)

                return {"schema": report, "drift_status": drift_status}
            except Exception as e:
                mlflow.log_text(traceback.format_exc(), "data_validation_traceback.txt")
                logger.exception("Exception occured while validating the datasets.")
                raise BankMarketingException(e, sys) from e
