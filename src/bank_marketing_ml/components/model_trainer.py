from src.bank_marketing_ml.exception import BankMarketingException
from src.bank_marketing_ml import logger
from src.bank_marketing_ml.config.configuration import ModelTrainerConfig
from catboost import CatBoostClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.svm import SVC
import optuna
from optuna.samplers import TPESampler
from sklearn.model_selection import StratifiedKFold, cross_val_score
from src.bank_marketing_ml.utils.common import load_arr, save_bin

import mlflow
import traceback
import sys
import numpy as np


class ModelTrainer:
    def __init__(self, config: ModelTrainerConfig) -> None:
        self.config = config

    def create_model(self, trial: optuna.Trial, model_name: str):
        if model_name == "CatBoostClassifier":
            cat_params = self.config.MODEL_PARAMS.CatBoostClassifier
            return CatBoostClassifier(
                iterations=trial.suggest_int(
                    "iterations", cat_params.iterations.low, cat_params.iterations.high
                ),
                depth=trial.suggest_int(
                    "depth", cat_params.depth.low, cat_params.depth.high
                ),
                learning_rate=trial.suggest_float(
                    "learning_rate",
                    cat_params.learning_rate.low,
                    cat_params.learning_rate.high,
                    log=cat_params.learning_rate.log,
                ),
                l2_leaf_reg=trial.suggest_float(
                    "l2_leaf_reg",
                    cat_params.l2_leaf_reg.low,
                    cat_params.l2_leaf_reg.high,
                ),
                random_strength=trial.suggest_float(
                    "random_strength",
                    cat_params.random_strength.low,
                    cat_params.random_strength.high,
                ),
                bagging_temperature=trial.suggest_float(
                    "bagging_temperature",
                    cat_params.bagging_temperature.low,
                    cat_params.bagging_temperature.high,
                ),
                verbose=False,
                random_seed=self.config.MODEL_PARAMS.random_state,
                thread_count=1,
            )

        elif model_name == "GradientBoostingClassifier":
            gbc_params = self.config.MODEL_PARAMS.GradientBoostingClassifier
            return GradientBoostingClassifier(
                n_estimators=trial.suggest_int(
                    "n_estimators",
                    gbc_params.n_estimators.low,
                    gbc_params.n_estimators.high,
                ),
                learning_rate=trial.suggest_float(
                    "learning_rate",
                    gbc_params.learning_rate.low,
                    gbc_params.learning_rate.high,
                    log=gbc_params.learning_rate.log,
                ),
                max_depth=trial.suggest_int(
                    "max_depth", gbc_params.max_depth.low, gbc_params.max_depth.high
                ),
                subsample=trial.suggest_float(
                    "subsample", gbc_params.subsample.low, gbc_params.subsample.high
                ),
                min_samples_split=trial.suggest_int(
                    "min_samples_split",
                    gbc_params.min_samples_split.low,
                    gbc_params.min_samples_split.high,
                ),
                min_samples_leaf=trial.suggest_int(
                    "min_samples_leaf",
                    gbc_params.min_samples_leaf.low,
                    gbc_params.min_samples_leaf.high,
                ),
                random_state=self.config.MODEL_PARAMS.random_state,
            )

        elif model_name == "RandomForestClassifier":
            rf_params = self.config.MODEL_PARAMS.RandomForestClassifier
            return RandomForestClassifier(
                n_estimators=trial.suggest_int(
                    "n_estimators",
                    rf_params.n_estimators.low,
                    rf_params.n_estimators.high,
                ),
                max_depth=trial.suggest_int(
                    "max_depth", rf_params.max_depth.low, rf_params.max_depth.high
                ),
                min_samples_split=trial.suggest_int(
                    "min_samples_split",
                    rf_params.min_samples_split.low,
                    rf_params.min_samples_split.high,
                ),
                min_samples_leaf=trial.suggest_int(
                    "min_samples_leaf",
                    rf_params.min_samples_leaf.low,
                    rf_params.min_samples_leaf.high,
                ),
                max_features=trial.suggest_categorical(
                    "max_features", rf_params.max_features.choices
                ),
                bootstrap=rf_params.bootstrap,
                class_weight=rf_params.class_weight,
                random_state=self.config.MODEL_PARAMS.random_state,
                n_jobs=1,  # Keep 1 here since cross_val_score uses n_jobs
            )

        elif model_name == "SVC":
            svc_params = self.config.MODEL_PARAMS.SVC
            kernel = trial.suggest_categorical("kernel", svc_params.kernel.choices)
            degree = (
                trial.suggest_int(
                    "degree", svc_params.degree.low, svc_params.degree.high
                )
                if kernel == "poly"
                else 3
            )
            gamma = (
                trial.suggest_float(
                    "gamma", svc_params.gamma.low, svc_params.gamma.high, log=True
                )
                if kernel in ["rbf", "poly", "sigmoid"]
                else "scale"
            )
            return SVC(
                C=trial.suggest_float(
                    "C", svc_params.C.low, svc_params.C.high, log=True
                ),
                kernel=kernel,
                degree=degree,
                gamma=gamma,
                class_weight=svc_params.class_weight,
                probability=svc_params.probability,
                random_state=self.config.MODEL_PARAMS.random_state,
            )
        else:
            raise ValueError(f"Unknown model: {model_name}")

    def initiate_trainer(self):
        """
        ModelTrainer handles hyperparameter optimization, model selection,
        and training using Optuna and stratified K-fold cross-validation.

        The component evaluates four classifiers:
            1. SVC
            2. CatBoostClassifier
            3. GradientBoostingClassifier
            4. RandomForestClassifier

        The training process involves:
            1. Loading transformed training data.
            2. Separating features and target variables.
            3. Optimizing model hyperparameters using Optuna (TPE sampler).
            4. Evaluating models using stratified K-fold cross-validation.
            5. Selecting the best model based on the configured scoring metric.
            6. Retraining the best model on the complete training dataset.
            7. Saving the trained model.
            8. Logging parameters, metrics, and training status using MLflow.

        Attributes:
            config (ModelTrainerConfig): Configuration containing training
            data paths, optimization settings, and model artifact details.
        """
        with mlflow.start_run(nested=True, run_name="Training Model"):
            try:
                logger.info("Loading the train array for model training")
                train_arr = load_arr(self.config.train_arr)

                logger.info("Splitting the array into X, y train...")
                X_train, y_train = train_arr[:, :-1], train_arr[:, -1]

                logger.info("Initializing StratifiedKFold")
                cv = StratifiedKFold(
                    n_splits=self.config.MODEL_PARAMS.cv_folds,
                    shuffle=True,
                    random_state=self.config.MODEL_PARAMS.random_state,
                )

                models = [
                    "SVC",
                    "CatBoostClassifier",
                    "GradientBoostingClassifier",
                    "RandomForestClassifier",
                ]

                best_score = -1.0
                best_model_params = None
                best_model_name = None

                for model_name in models:
                    logger.info(f"Starting Optuna optimization for model: {model_name}")

                    # Separate nested run per model prevents MLflow param overwrite errors
                    with mlflow.start_run(nested=True, run_name=model_name):

                        def objective(trial):
                            model = self.create_model(trial, model_name)
                            scores = cross_val_score(
                                cv=cv,
                                estimator=model,
                                X=X_train,
                                y=y_train,
                                scoring=self.config.MODEL_PARAMS.scoring,
                                n_jobs=self.config.MODEL_PARAMS.n_jobs,
                            )
                            return float(np.mean(scores))

                        study = optuna.create_study(
                            direction="maximize",
                            study_name=model_name,
                            sampler=TPESampler(
                                seed=self.config.MODEL_PARAMS.random_state
                            ),
                        )

                        study.optimize(
                            objective,
                            n_trials=self.config.MODEL_PARAMS.n_trials,
                            show_progress_bar=True,
                        )

                        model_score = study.best_value
                        model_params = study.best_params

                        logger.info(f"{model_name} Best Score: {model_score:.4f}")
                        logger.info(f"{model_name} Best Parameters: {model_params}")

                        mlflow.log_param("model_name", model_name)
                        mlflow.log_param("optimization", "Optuna_TPE")
                        mlflow.log_param("n_trials", self.config.MODEL_PARAMS.n_trials)
                        mlflow.log_param("cv_folds", self.config.MODEL_PARAMS.cv_folds)
                        mlflow.log_param(
                            "scoring_metric", self.config.MODEL_PARAMS.scoring
                        )

                        mlflow.log_params(model_params)
                        mlflow.log_metric(
                            f"best_cv_{self.config.MODEL_PARAMS.scoring}", model_score
                        )
                        mlflow.set_tag("Optimization_Status", "Success")

                        if model_score > best_score:
                            best_score = model_score
                            best_model_name = model_name
                            best_model_params = model_params

                if best_model_name is None or best_model_params is None:
                    raise ValueError("Optuna model optimization failed.")

                logger.info(f"Best Model: {best_model_name}")
                logger.info(f"Best CV Score: {best_score:.4f}")
                logger.info(
                    "Building and retraining best model on complete training data."
                )

                best_model = self.create_final_study(best_model_name, best_model_params)
                best_model.fit(X_train, y_train)

                train_accuracy = best_model.score(X_train, y_train)
                logger.info(f"Best model training accuracy: {train_accuracy:.4f}")

                logger.info("Saving the model into the artifacts folder...")
                self.config.model_path.parent.mkdir(parents=True, exist_ok=True)
                save_bin(self.config.model_path, best_model)

                mlflow.log_param("best_model_name", best_model_name)
                mlflow.log_params(best_model_params)
                mlflow.log_metric(
                    f"best_cv_{self.config.MODEL_PARAMS.scoring}", best_score
                )
                mlflow.log_metric("train_accuracy", train_accuracy)
                mlflow.set_tag("Training_Status", "Pass")

                logger.info("Optuna model training completed successfully.")

                return {
                    "model_name": best_model_name,
                    "model_path": self.config.model_path,
                    "cv_score": best_score,
                    "best_params": best_model_params,
                }

            except Exception as e:
                mlflow.log_text(traceback.format_exc(), "model_trainer_traceback.txt")
                logger.exception("Exception occurred while training the model.")
                raise BankMarketingException(e, sys) from e

    def create_final_study(self, model_name: str, params: dict):
        if model_name == "SVC":
            svc_params = self.config.MODEL_PARAMS.SVC
            return SVC(
                **params,
                class_weight=svc_params.class_weight,
                probability=svc_params.probability,
                random_state=self.config.MODEL_PARAMS.random_state,
            )

        elif model_name == "CatBoostClassifier":
            return CatBoostClassifier(
                **params,
                verbose=False,
                random_seed=self.config.MODEL_PARAMS.random_state,
                thread_count=self.config.MODEL_PARAMS.n_jobs,
            )

        elif model_name == "GradientBoostingClassifier":
            return GradientBoostingClassifier(
                **params,
                random_state=self.config.MODEL_PARAMS.random_state,
            )

        elif model_name == "RandomForestClassifier":
            rf_params = self.config.MODEL_PARAMS.RandomForestClassifier
            return RandomForestClassifier(
                **params,
                bootstrap=rf_params.bootstrap,
                class_weight=rf_params.class_weight,
                random_state=self.config.MODEL_PARAMS.random_state,
                n_jobs=self.config.MODEL_PARAMS.n_jobs,
            )

        else:
            raise ValueError(f"Unknown model: {model_name}")
