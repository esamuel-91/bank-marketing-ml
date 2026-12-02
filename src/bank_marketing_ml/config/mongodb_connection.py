import pymongo
from dotenv import load_dotenv
from from_root import from_root
import certifi

from src.bank_marketing_ml.exception import BankMarketingException
from src.bank_marketing_ml import logger
from src.bank_marketing_ml.utils.common import get_env_var

import sys

ENV_DIR = from_root("atlas-credentials.env")
load_dotenv(ENV_DIR)
ca = certifi.where()


class MongoDBClinet:
    """
    Establishes a connection with the mongo client using the URI KEY.
    Checks the client connection using ping method.
        - if connected:
            connects the client to the specific database.

    Raises:
        ValueError: if databse_name is empty or not set
        ConnectionError: if connection to the client failed

    Return:
        - None
    """

    client = None

    def __init__(self, database_name: str) -> None:
        self.database_name = database_name

        try:
            logger.info("Fetching the URI key..")
            mongo_uri = get_env_var("MONGODB_URI")

            logger.info("Trying to connect to the mongo client..")
            MongoDBClinet.client = pymongo.MongoClient(mongo_uri, tlsCAFile=ca)

            logger.info("Checking the status of the client connection.")
            response = MongoDBClinet.client.admin.command("ping")

            if response.get("ok") != 1.0:
                raise ConnectionError("Client Connection Failed!")

            if not self.database_name:
                raise ValueError("Database name is not set or empty.")

            self.client = MongoDBClinet.client
            self.database = self.client[self.database_name]

            logger.info(
                f"Successfully connected to the MongoDB Database: {self.database_name}"
            )

        except Exception as e:
            logger.exception(
                f"Exception occured while connecting to specific database: {self.database_name}"
            )
            raise BankMarketingException(e, sys) from e
