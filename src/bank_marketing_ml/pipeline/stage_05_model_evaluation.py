from src.bank_marketing_ml.config.configuration import ConfigurationManager
from src.bank_marketing_ml.components.model_evaluation import ModelEvalution

class ModelEvaluationTrainingPipeline:
    def __init__(self) -> None:
        pass

    def main(self):
        config = ConfigurationManager()
        evaluation_config = config.get_evaluation_config()
        model_evaluation = ModelEvalution(
            config=evaluation_config
        )

        model_evaluation.initiate_evaluation()