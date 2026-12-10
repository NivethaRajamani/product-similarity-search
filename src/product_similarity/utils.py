import logging
import time
from contextlib import contextmanager


def get_logger(name: str = "product_similarity") -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%H:%M:%S"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger


@contextmanager
def timer(label: str, logger: logging.Logger | None = None):
    log = logger or get_logger()
    start = time.perf_counter()
    yield
    log.info("%s done in %.1fs", label, time.perf_counter() - start)
