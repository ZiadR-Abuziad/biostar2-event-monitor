from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # BioStar2
    BIOSTAR2_URL: str = "https://localhost:443"
    BIOSTAR2_USER: str = "admin"
    BIOSTAR2_PASSWORD: str = "password"
    BIOSTAR2_VERIFY_SSL: bool = False

    # Face matching
    MATCH_THRESHOLD: float = 0.40
    CACHE_REFRESH_MINUTES: int = 10

    # Server
    HOST: str = "0.0.0.0"
    PORT: int = 8000

    # Event monitor
    EVENT_SERVER_PORT: int = 8001
    EVENT_POLL_INTERVAL: int = 3

    # Filter events to specific device only
    # Set to the device ID you want to monitor
    # Leave empty to monitor ALL devices
    BIOSTAR2_DEVICE_ID: str = "543665967"

    # Client delivery
    CLIENT_WEBHOOK_URL: str = ""

    # Telegram
    TELEGRAM_BOT_TOKEN: str = ""
    MIDDLEWARE_URL: str = "http://localhost:8000"

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


settings = Settings()
