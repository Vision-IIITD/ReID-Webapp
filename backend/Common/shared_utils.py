import os
import psycopg2
from psycopg2.extras import DictCursor
import logging
from dotenv import load_dotenv
from logging.config import dictConfig

LOGGING_CONFIG = {
    "version": 1,
    "disable_existing_loggers": False,
    "formatters": {
        "default": {
            "format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        },
    },
    "handlers": {
        "console": {
            "class": "logging.StreamHandler",
            "formatter": "default",
            "level": "DEBUG",
        },
    },
    "loggers": {
        "wildlife": {
            "handlers": ["console"],
            "level": "DEBUG",
            "propagate": True,
        },
        # uvicorn's own lines (startup, errors, one line per request) in the same dated format.
        # uvicorn sets its loggers up before it imports the app, so this replaces its handlers.
        "uvicorn": {"handlers": ["console"], "level": "INFO", "propagate": False},
        "uvicorn.error": {"level": "INFO"},
        "uvicorn.access": {"handlers": ["console"], "level": "INFO", "propagate": False},
    },
}
dictConfig(LOGGING_CONFIG)
logger = logging.getLogger("wildlife")
load_dotenv()

DB_CONFIG = {
    "dbname": os.getenv('DB_NAME', 'wildlife_monitoring'),
    "user": os.getenv('DB_USER', 'postgres'),
    "password": os.getenv('DB_PASSWORD', 'admin'),
    "host": os.getenv('DB_HOST', 'localhost'),
    "port": os.getenv('DB_PORT', '5432')
}

# Define upload directory with absolute path for better reliability
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UPLOAD_DIR = os.path.join(BASE_DIR, os.getenv('UPLOAD_DIR', 'uploads'))
REID_UPLOAD_DIR = os.getenv('REID_UPLOAD_DIR')

# Create upload directory and subdirectories
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(os.path.join(UPLOAD_DIR, "reid"), exist_ok=True)

def get_db_connection():
    conn = psycopg2.connect(**DB_CONFIG, cursor_factory=DictCursor)
    return conn
