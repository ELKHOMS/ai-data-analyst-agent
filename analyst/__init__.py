"""AI Data Analyst Agent: profile, clean, explore and question tabular data."""

from .cleaning import CleaningLog, CleaningOptions, clean_dataframe
from .loader import DataLoadError, LoadedDataset, load_bytes, load_path
from .nlq import AnswerResult, DataAnalystAgent
from .profiling import DatasetProfile, profile_dataset

__all__ = [
    "AnswerResult",
    "CleaningLog",
    "CleaningOptions",
    "DataAnalystAgent",
    "DataLoadError",
    "DatasetProfile",
    "LoadedDataset",
    "clean_dataframe",
    "load_bytes",
    "load_path",
    "profile_dataset",
]
__version__ = "1.0.0"
