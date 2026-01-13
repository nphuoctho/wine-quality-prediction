"""Logging Module"""

import logging
import sys
from enum import Enum
from pathlib import Path

from wine_quality.utils.utils import get_project_root


class LogLevel(Enum):
    """Enum for log levels to avoid magic strings"""

    DEBUG = logging.DEBUG
    INFO = logging.INFO
    WARNING = logging.WARNING
    ERROR = logging.ERROR
    CRITICAL = logging.CRITICAL


class LoggerConfig:
    """Configuration class for logger settings"""

    def __init__(
        self,
        log_dir: Path = get_project_root() / "logs",
        log_file: str = "pipeline.log",
        console_level: LogLevel = LogLevel.INFO,
        file_level: LogLevel = LogLevel.DEBUG,
        format_string: str | None = None,
        date_format: str = "%Y-%m-%d %H:%M:%S",
    ) -> None:
        self.log_dir = log_dir
        self.log_file = log_file
        self.console_level = console_level
        self.file_level = file_level
        self.format_string = format_string or (
            "[%(asctime)s] [%(levelname)s] [%(name)s:%(lineno)d] - %(message)s"
        )
        self.date_format = date_format

        # Ensure log directory exists
        self.log_dir.mkdir(parents=True, exist_ok=True)

    @property
    def log_path(self) -> Path:
        """Full path to log file"""
        return self.log_dir / self.log_file


class LoggerFactory:
    """Factory class for creating loggers"""

    _config: LoggerConfig | None = None
    _loggers: dict[str, logging.Logger] = {}

    @classmethod
    def configure(cls, config: LoggerConfig) -> None:
        """
        Configure the logger factory with global settings
        Call this once at application startup
        """

        cls._config = config
        cls._loggers.clear()  # Clear cached loggers on reconfiguration

    @classmethod
    def get_logger(cls, name: str) -> logging.Logger:
        """
        Get or create a logger with specified name
        Uses caching to avoid duplicate handler setup

        Args:
            name (str): Logger name (typically __name__ of calling module)

        Returns:
            Configured logger instance
        """

        # Return cached logger if exists
        if name in cls._loggers:
            return cls._loggers[name]

        # Use default config if not configured
        if cls._config is None:
            cls._config = LoggerConfig()

        # Create and configure logger
        logger = cls._create_logger(name, cls._config)
        cls._loggers[name] = logger

        return logger

    @classmethod
    def _create_logger(cls, name: str, config: LoggerConfig) -> logging.Logger:
        """Internal method to create and configure a logger"""

        logger = logging.getLogger(name)

        # Avoid duplicate handlers if logger already exists
        if logger.handlers:
            return logger

        logger.setLevel(logging.DEBUG)  # Capture all levels, filter at handler level
        logger.propagate = False  # Prevent duplicate logs from parent loggers

        # Create formatter
        formatter = logging.Formatter(
            fmt=config.format_string, datefmt=config.date_format
        )

        # Add handlers
        logger.addHandler(cls._create_console_handler(config, formatter))
        logger.addHandler(cls._create_file_handler(config, formatter))

        return logger

    @classmethod
    def _create_console_handler(
        cls, config: LoggerConfig, formatter: logging.Formatter
    ) -> logging.StreamHandler:
        """Create console handler with configuration"""
        handler = logging.StreamHandler(sys.stdout)
        handler.setLevel(config.console_level.value)
        handler.setFormatter(formatter)
        return handler

    @classmethod
    def _create_file_handler(
        cls, config: LoggerConfig, formatter: logging.Formatter
    ) -> logging.FileHandler:
        """Create file handler with configuration"""
        handler = logging.FileHandler(config.log_path, mode="a", encoding="utf-8")
        handler.setLevel(config.file_level.value)
        handler.setFormatter(formatter)
        return handler

    @classmethod
    def reset(cls) -> None:
        """Reset factory state"""
        cls._config = None
        cls._loggers.clear()
