import logging
import os


class LoggerManager:
    @staticmethod
    def setup_logging(log_filename="DefaultEvents.log", log_dir="logs"):
        """Return a logger named ``log_filename`` that writes to ``log_dir/log_filename`` and the console."""
        os.makedirs(log_dir, exist_ok=True)
        full_log_path = os.path.join(log_dir, log_filename)

        logger = logging.getLogger(log_filename)
        logger.setLevel(logging.INFO)

        if not logger.hasHandlers():
            formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s', datefmt='%Y-%m-%d %H:%M:%S')

            file_handler = logging.FileHandler(full_log_path, mode='w')
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)

            console_handler = logging.StreamHandler()
            console_handler.setFormatter(formatter)
            logger.addHandler(console_handler)

        return logger