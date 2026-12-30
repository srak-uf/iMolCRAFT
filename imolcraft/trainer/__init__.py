from .._lazy import lazy_exports, use_double_precision

use_double_precision()

__getattr__, __dir__ = lazy_exports(__name__, {
    "trainer": [
        "BaseTrainer",
        "DihedralTrainer",
        "DistanceTrainer",
        "TARGET_LOG_MODES",
        "ThermodynamicTrainer",
        "plot_learning_curve",
    ],
    "selection": [
        "DEFAULT_LOSS_TOL",
        "EpochSelection",
        "HISTORY_KEYS",
        "LOSS_MEDIAN_WINDOW",
        "LOSS_WARN_RATIO",
        "MIN_POINTS",
        "WINDOW_MAX",
        "WINDOW_MIN",
        "extract_history",
        "format_epoch_selection",
        "load_history",
        "select_epoch",
    ],
})
