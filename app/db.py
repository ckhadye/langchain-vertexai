import os
from functools import lru_cache

import pg8000
from google.cloud.sql.connector import Connector
from langchain_community.vectorstores.pgvector import PGVector
from langchain_google_vertexai import VertexAIEmbeddings

# --- Constants ---
DB_INSTANCE_NAME = os.environ["DB_INSTANCE_NAME"]
DB_USER = os.environ["DB_USER"]
DB_PASS = os.environ["DB_PASS"]
DB_NAME = os.environ["DB_NAME"]
EMBEDDING_MODEL_NAME = "text-embedding-005"


@lru_cache
def get_connector() -> Connector:
    """Cached function to initialize the Cloud SQL Connector."""
    return Connector()


def getconn() -> pg8000.dbapi.Connection:
    """Function to create a database connection."""
    conn: pg8000.dbapi.Connection = get_connector().connect(
        DB_INSTANCE_NAME,
        "pg8000",
        user=DB_USER,
        password=DB_PASS,
        db=DB_NAME,
    )
    return conn


embedding_function = VertexAIEmbeddings(model_name=EMBEDDING_MODEL_NAME)

vectorstore = PGVector(
    connection_string="postgresql+pg8000://",
    use_jsonb=True,
    engine_args=dict(creator=getconn),
    embedding_function=embedding_function,
)