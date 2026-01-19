from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    APP_NAME: str
    EMBEDDING_MODEL: str

    QDRANT_ENDPOINT: str
    QDRANT_API_KEY: str
    QDRANT_COLLECTION: str

    MAX_WEB_RESULTS: int = 5

    MAX_HITS: int = 3

    class Config:
        env_file = ".env"


settings = Settings()
