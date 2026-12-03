from src.bank_marketing_ml.exception import BankMarketingException
from src.bank_marketing_ml import logger
from src.bank_marketing_ml.utils.common import load_bin, load_arr, save_json
from src.bank_marketing_ml.config.configuration import ModelEvaluationConfig
from sklearn.metrics import confusion_matrix,accuracy_score,precision_score,recall_score,f1_score,roc_auc_score
import mlflow
import traceback
import sys 

import numpy as np

class ModelEvalution:
    def __init__(self, config: ModelEvaluationConfig) -> None:
        self.config = config

    def initiate_evaluation(self):
        with mlflow.start_run(nested=True, run_name='Evaluating Model'):
            try:
                logger.info('Loading the model..')
                model = load_bin(self.config.model_path)
                
                logger.info('Fetching the array file..')
                test_arr = load_arr(self.config.test_arr)

                logger.info('Splitting the array into X,y..')
                X_test,y_test = (
                    test_arr[:,:-1],
                    test_arr[:,-1]
                )

                logger.info('Making predictions using test dataset..')
                y_pred = model.predict(X_test)
                if hasattr(model,'predict_proba'):
                    y_proba = model.predict_proba(X_test)[:,1]
                elif hasattr(model,'decision_function'):
                    y_proba = model.decision_function(X_test)
                else:
                    y_proba = None

                logger.info('Evaluating the model..')
                accuracy,confi_matrix,precision,recall,f1,roc_auc = self._eval_model(y_test,y_pred,proba=y_proba)

                target_metric = self.config.EVALUATION_PARAMS.metric_name
                threshold = float(self.config.EVALUATION_PARAMS.threshold)

                numeric_metrics = {
                    'accuracy': float(accuracy),
                    'precision':float(precision),
                    'recall':float(recall),
                    'f1':float(f1),
                    'roc_auc':float(roc_auc) if roc_auc is not None else None
                }

                metric_value = numeric_metrics[target_metric]
                passed_threshold = (metric_value is not None and metric_value >= threshold)

                evaluation_metrics = {
                    **numeric_metrics,
                    'threshold_metric':target_metric,
                    'threshold':threshold,
                    'passed_threshold':passed_threshold,
                    'confusion_matrix':confi_matrix.tolist()
                }

                logger.info('Saving the Evaluation metrics into the artifacts folder...')
                self.config.metrics_file_path.parent.mkdir(parents=True,exist_ok=True)
                save_json(
                    self.config.metrics_file_path,
                    evaluation_metrics
                )

                mlflow.log_metrics({
                    k:v for k, v in numeric_metrics.items() if v is not None
                })

                mlflow.log_param("threshold_metric", target_metric)
                mlflow.log_param("threshold", threshold)

                mlflow.log_artifact(
                    str(self.config.metrics_file_path),
                    artifact_path='evaluation_report'
                )

                if passed_threshold:
                    logger.info(
                        f"Model PASSED threshold ({target_metric}={metric_value:.4f} >= {threshold:.4f})."
                    )
                    mlflow.set_tag("Evaluation_Status", "Pass")
                else:
                    logger.warning(
                        f"Model BELOW threshold ({target_metric}={metric_value:.4f} < {threshold:.4f}). Retraining required."
                    )
                    mlflow.set_tag("Evaluation_Status", "Below_Threshold")

                return {
                    "passed_threshold": passed_threshold,
                    "metric_value": metric_value,
                    "threshold": threshold,
                    "metrics": evaluation_metrics,
                }

            except Exception as e:
                mlflow.set_tag("Evaluation_Status", "Fail")
                mlflow.log_text(
                    traceback.format_exc(),
                    "model_evaluation_traceback.txt"
                )
                logger.exception("Exception occured while evaluating the model.")
                raise BankMarketingException(e,sys) from e

    def _eval_model(self, true,predict,proba=None):
        try:
            accuracy = accuracy_score(true,predict)
            confi_matrix = confusion_matrix(true,predict)
            precision = precision_score(true,predict)
            recall = recall_score(true,predict)
            f1 = f1_score(true,predict)

            if proba is not None:
                roc_auc = roc_auc_score(true,proba)
            else:
                roc_auc = np.nan

            return accuracy,confi_matrix,precision,recall,f1,roc_auc
        except Exception as e:
            logger.exception("Exception occured while evaluating metrics.")
            raise BankMarketingException(e,sys) from e