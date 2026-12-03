from src.bank_marketing_ml.exception import BankMarketingException
from src.bank_marketing_ml import logger

from src.bank_marketing_ml.pipeline.stage_01_data_ingestion import DataIngestionTrainingPipeline
from src.bank_marketing_ml.pipeline.stage_02_data_validation import DataValidationTrainingPipeline
from src.bank_marketing_ml.pipeline.stage_03_data_transformation import DataTransformationTrainingPipeline
from src.bank_marketing_ml.pipeline.stage_04_model_trainer import ModelTrainerTrainingPipeline
from src.bank_marketing_ml.pipeline.stage_05_model_evaluation import ModelEvaluationTrainingPipeline

import mlflow
import argparse
import sys


class TrainingPipeline:
    def __init__(self, max_retrain_attempts: int = 3) -> None:
        self.max_retrain_attempts = max_retrain_attempts
        self.stages = {
            "data_ingestion": (
                "Data Ingestion Stage",
                DataIngestionTrainingPipeline,
            ),
            "data_validation": (
                "Data Validation Stage",
                DataValidationTrainingPipeline,
            ),
            "data_transformation": (
                "Data Transformation Stage",
                DataTransformationTrainingPipeline,
            ),
            "model_trainer": (
                "Model Trainer Stage",
                ModelTrainerTrainingPipeline,
            ),
            "model_evaluation": (
                "Model Evaluation Stage",
                ModelEvaluationTrainingPipeline,
            ),
        }

    def run_stages(self, stage_name: str):
        if stage_name not in self.stages:
            raise ValueError(f"Invalid Stage: {stage_name}")

        stage_title, pipeline_class = self.stages[stage_name]

        try:
            logger.info(f">>>>> {stage_title} started <<<<<")
            pipeline = pipeline_class()
            result = pipeline.main()
            logger.info(
                f">>>>> {stage_title} completed successfully <<<<<\nx=========x"
            )
            return result
        except Exception as e:
            logger.exception(f"Exception occurred while running stage: {stage_name}")
            raise BankMarketingException(e, sys) from e

    def train_and_evaluate_with_retry(self):
        """Runs model_trainer and model_evaluation, retraining if threshold is missed."""
        last_eval_result = None

        for attempt in range(1, self.max_retrain_attempts + 1):
            logger.info(
                f"=== Model Train & Eval Attempt {attempt}/{self.max_retrain_attempts} ==="
            )
            self.run_stages("model_trainer")
            eval_result = self.run_stages("model_evaluation")
            last_eval_result = eval_result

            if not isinstance(eval_result, dict) or "passed_threshold" not in eval_result:
                logger.warning(
                    "ModelEvaluationTrainingPipeline.main() did not return threshold status; skipping retry check."
                )
                return eval_result

            if eval_result["passed_threshold"]:
                logger.info(
                    f"Model passed evaluation threshold on attempt {attempt} "
                    f"({eval_result['metric_value']:.4f} >= {eval_result['threshold']:.4f})."
                )
                mlflow.log_metric("retrain_attempts_used", attempt)
                return eval_result

            if attempt < self.max_retrain_attempts:
                logger.warning(
                    f"Evaluation threshold NOT met on attempt {attempt} "
                    f"({eval_result['metric_value']:.4f} < {eval_result['threshold']:.4f}). "
                    "Retraining model..."
                )

        raise RuntimeError(
            f"Model failed to meet evaluation threshold ({last_eval_result['threshold']:.4f}) "
            f"after {self.max_retrain_attempts} attempts "
            f"(last score: {last_eval_result['metric_value']:.4f})."
        )

    def run_all(self):
        for stage_name in ["data_ingestion", "data_validation", "data_transformation"]:
            self.run_stages(stage_name=stage_name)

        self.train_and_evaluate_with_retry()


def main():
    parser = argparse.ArgumentParser(
        description="Bank Marketing ML Training Pipeline"
    )

    parser.add_argument(
        "stage",
        nargs="?",
        default="all",
        choices=[
            "all",
            "data_ingestion",
            "data_validation",
            "data_transformation",
            "model_trainer",
            "model_evaluation",
        ],
        help="Specify the stage name to be initialized.",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=3,
        help="Maximum training attempts if evaluation threshold is not met.",
    )

    args = parser.parse_args()

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_registry_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("Bank Marketing")

    with mlflow.start_run(run_name=args.stage):
        try:
            pipeline = TrainingPipeline(max_retrain_attempts=args.max_retries)
            if args.stage == "all":
                pipeline.run_all()
            elif args.stage == "model_evaluation":
                # Also supports retrying if running evaluation standalone
                eval_result = pipeline.run_stages("model_evaluation")
                if (
                    isinstance(eval_result, dict)
                    and not eval_result.get("passed_threshold", True)
                ):
                    logger.warning(
                        "Standalone evaluation missed threshold. Triggering retrain loop..."
                    )
                    pipeline.train_and_evaluate_with_retry()
            else:
                pipeline.run_stages(args.stage)
        except Exception as e:
            logger.exception("Training Pipeline Execution Failed.")
            raise BankMarketingException(e, sys) from e


if __name__ == "__main__":
    main()