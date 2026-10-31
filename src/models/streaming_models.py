"""
Online Streaming Anomaly Detection Pipeline.
Implements the 9 unsupervised online anomaly detection models from Ray & Susan (2025):
1. HST (Half-Space Trees)
2. QF_OCSVM (Quantile Filter One-Class SVM)
3. QF_HST (Quantile Filter Half-Space Trees)
4. TF_HST (Threshold Filter Half-Space Trees)
5. HBOS (Histogram-Based Outlier Score)
6. KitNet (Ensemble Autoencoders)
7. RRCF (Robust Random Cut Forest)
8. IForestASD (Isolation Forest for Streaming Data)
9. KNNCAD (KNN Conformal Anomaly Detector)
Evaluates on streaming data in terms of: Accuracy, ROCAUC, Recall, Geometric Mean.
"""

import numpy as np
from typing import List, Tuple
from river import anomaly, compose, preprocessing, stream
from pyod.models.hbos import HBOS
import pysad.models
from pysad.models.integrations import ReferenceWindowModel
from pysad.transform.postprocessing import RunningAveragePostprocessor
from pysad.transform.probability_calibration import GaussianTailProbabilityCalibrator


def run_hst(X: np.ndarray, y: np.ndarray, threshold: float = 0.80) -> Tuple[List[int], List[float]]:
    model = compose.Pipeline(anomaly.HalfSpaceTrees(seed=42))
    preds, scores = [], []
    for xi, yi in stream.iter_array(X, y):
        s = model.score_one(xi)
        model.learn_one(xi)
        scores.append(s)
        preds.append(1 if s > threshold else 0)
    return preds, scores


def run_qf_ocsvm(X: np.ndarray, y: np.ndarray, nu: float = 1.0, q: float = 0.69) -> Tuple[List[int], List[float]]:
    model = anomaly.QuantileFilter(anomaly.OneClassSVM(nu=nu), q=q)
    preds, scores = [], []
    for xi, yi in stream.iter_array(X, y):
        s = model.score_one(xi)
        is_anom = model.classify(s)
        model.learn_one(xi)
        scores.append(s)
        preds.append(int(is_anom))
    max_s = max(scores) if scores and max(scores) > 0 else 1.0
    norm_scores = [s / max_s for s in scores]
    return preds, norm_scores


def run_qf_hst(X: np.ndarray, y: np.ndarray, q: float = 0.58) -> Tuple[List[int], List[float]]:
    model = compose.Pipeline(
        preprocessing.StandardScaler(),
        anomaly.QuantileFilter(anomaly.HalfSpaceTrees(seed=42), q=q)
    )
    preds, scores = [], []
    for xi, yi in stream.iter_array(X, y):
        s = model.score_one(xi)
        model.learn_one(xi)
        scores.append(s)
        is_anom = model['QuantileFilter'].classify(s)
        preds.append(int(is_anom))
    return preds, scores


def run_tf_hst(X: np.ndarray, y: np.ndarray, threshold: float = 0.99, final_thresh: float = 0.95) -> Tuple[List[int], List[float]]:
    model = anomaly.ThresholdFilter(anomaly.HalfSpaceTrees(), threshold=threshold)
    preds, scores = [], []
    for xi, yi in stream.iter_array(X, y):
        s = model.score_one(xi)
        model.learn_one(xi)
        scores.append(s)
        preds.append(1 if s > final_thresh else 0)
    return preds, scores


def run_hbos(X: np.ndarray, y: np.ndarray, window_size: int = 500, sliding_size: int = 200) -> Tuple[List[int], List[float]]:
    model = ReferenceWindowModel(model_cls=HBOS, window_size=window_size, sliding_size=sliding_size)
    postproc = RunningAveragePostprocessor(window_size=200)
    preds, scores = [], []
    
    # Process stream
    for row in X:
        norm = np.linalg.norm(row)
        arr = row / norm if norm > 0 else row
        s = model.fit_score_partial(arr)
        s_avg = postproc.fit_transform_partial(s)
        scores.append(float(s_avg) if not np.isnan(s_avg) else 0.0)

    # Threshold for prediction (as in Ray & Susan: top quartile or mean+std)
    thresh = np.quantile(scores, 0.75)
    preds = [1 if s >= thresh else 0 for s in scores]
    return preds, scores


def run_kitnet(X: np.ndarray, y: np.ndarray) -> Tuple[List[int], List[float]]:
    model = pysad.models.KitNet(
        max_size_ae=20,
        grace_feature_mapping=1000,
        grace_anomaly_detector=2000,
        learning_rate=0.05,
        hidden_ratio=0.9
    )
    postprocessor = RunningAveragePostprocessor(window_size=500)
    calibrator = GaussianTailProbabilityCalibrator(running_statistics=True, window_size=2000)

    scores, preds = [], []
    for row in X:
        norm = np.linalg.norm(row)
        arr = row / norm if norm > 0 else row
        s = model.fit_score_partial(arr)
        s_avg = postprocessor.fit_transform_partial(s)
        cal_s = calibrator.fit_transform_partial(s_avg)
        scores.append(cal_s)
        # Anomaly threshold as in Ray & Susan: calibrated score <= 0.05
        preds.append(1 if cal_s <= 0.05 else 0)
    return preds, scores


def run_rrcf(X: np.ndarray, y: np.ndarray) -> Tuple[List[int], List[float]]:
    model = pysad.models.RobustRandomCutForest(num_trees=4, shingle_size=4, tree_size=256)
    postprocessor = RunningAveragePostprocessor(window_size=200)
    scores, preds = [], []
    for row in X:
        norm = np.linalg.norm(row)
        arr = row / norm if norm > 0 else row
        s = model.fit_score_partial(arr)
        s_avg = postprocessor.fit_transform_partial(s)
        scores.append(float(s_avg) if not np.isnan(s_avg) else 0.0)
    thresh = np.quantile(scores, 0.70)
    preds = [1 if s >= thresh else 0 for s in scores]
    return preds, scores


def run_iforest_asd(X: np.ndarray, y: np.ndarray) -> Tuple[List[int], List[float]]:
    model = pysad.models.IForestASD(window_size=512)
    postprocessor = RunningAveragePostprocessor(window_size=200)
    scores, preds = [], []
    for row in X:
        norm = np.linalg.norm(row)
        arr = row / norm if norm > 0 else row
        s = model.fit_score_partial(arr)
        s_avg = postprocessor.fit_transform_partial(s)
        scores.append(float(s_avg) if not np.isnan(s_avg) else 0.0)
    thresh = np.quantile(scores, 0.70)
    preds = [1 if s >= thresh else 0 for s in scores]
    return preds, scores


def run_knncad(X: np.ndarray, y: np.ndarray) -> Tuple[List[int], List[float]]:
    model = pysad.models.KNNCAD(probationary_period=100)
    postprocessor = RunningAveragePostprocessor(window_size=200)
    scores, preds = [], []
    for row in X:
        norm = np.linalg.norm(row)
        arr = np.array([norm])
        s = model.fit_score_partial(arr)
        s_avg = postprocessor.fit_transform_partial(s)
        scores.append(float(s_avg) if not np.isnan(s_avg) else 0.0)
    thresh = np.quantile(scores, 0.75)
    preds = [1 if s >= thresh else 0 for s in scores]
    return preds, scores
