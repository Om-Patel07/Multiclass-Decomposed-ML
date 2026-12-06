"""Evaluation: metrics, CV tuning, per-split evaluation, tables, stats tests, plots (Arya)."""
from src.eval.evaluate import evaluate_split, fit_predict, has_proba
from src.eval.metrics import (balanced_accuracy, calibration_metrics, classification_metrics, ece,
                              log_loss, macro_f1, ova_imbalance_ratio, per_class_recall,
                              reliability_curve)
from src.eval.stats import paired_wilcoxon, wilcoxon_table
from src.eval.tuning import lr_grid, tune

__all__ = ["evaluate_split", "fit_predict", "has_proba", "balanced_accuracy",
           "calibration_metrics", "classification_metrics", "ece", "log_loss", "macro_f1",
           "ova_imbalance_ratio", "per_class_recall", "reliability_curve",
           "paired_wilcoxon", "wilcoxon_table", "lr_grid", "tune"]