"""
File        : logger.py
Project     : NeuroBehaviour-Analysis
Description : Centralized logging utility for the entire project.
Author      : Anmol Kathayat
"""

import logging
from pathlib import Path


class ProjectLogger:
    """
    Creates and manages the project's logger.

    Features:
    - Console logging
    - File logging
    - Automatic log folder creation
    """

    LOG_FOLDER = Path("logs")
    LOG_FILE = LOG_FOLDER / "neurobehaviour.log"

    @staticmethod
    def get_logger(name: str = "NeuroBehaviour") -> logging.Logger:
        """
        Returns a configured logger instance.

        Parameters
        ----------
        name : str
            Name of the logger/module.

        Returns
        -------
        logging.Logger
        """

        # Create logs directory if it doesn't exist
        ProjectLogger.LOG_FOLDER.mkdir(parents=True, exist_ok=True)

        logger = logging.getLogger(name)

        # Prevent duplicate handlers
        if logger.hasHandlers():
            return logger

        logger.setLevel(logging.INFO)

        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S"
        )

        # Console Handler
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(formatter)

        # File Handler
        file_handler = logging.FileHandler(
            ProjectLogger.LOG_FILE,
            encoding="utf-8"
        )
        file_handler.setFormatter(formatter)

        logger.addHandler(console_handler)
        logger.addHandler(file_handler)

        return logger