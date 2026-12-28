"""S50 DeFogTrafficONNX5 and S51 PhysioNetMITBIH6: real public-dataset apps.

Both applications run on assets already vendored under ``public_assets``:
ten real street and scene JPEG images with the MobileNetV2 ONNX model
(``defog_vision``), and ten real PhysioNet MIT-BIH Format-212 two-lead ECG
slices at 360 Hz (``mitbih_ecg``).

Every stage is a pure, deterministic function of the request seed. The seed
selects the asset, so the response payload stays small and JSON-safe at every
hop; no ``numpy.ndarray`` is ever written into ``inputData``. Stages also work
when called standalone with ``{"seed": 1}`` (as the task-body calibrator does):
small module-level caches hold decoded or upstream arrays and are populated
lazily from deterministic helpers when an upstream payload key is absent.
"""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from .base import BaseTask

# Keep ONNX inference and image work single-threaded for stable CPU timing.
cv2.setNumThreads(1)

ASSETS_DIR = Path(__file__).resolve().parent / "public_assets"
VISION_DIR = ASSETS_DIR / "defog_vision"
ECG_DIR = ASSETS_DIR / "mitbih_ecg"
ONNX_PATH = VISION_DIR / "mobilenetv2-12.onnx"
VISION_IMAGES = tuple(sorted(VISION_DIR.glob("*.jpg")))
ECG_RECORDS = tuple(sorted(ECG_DIR.glob("*.dat")))

_SAMPLE_RATE_HZ = 360.0
_ECG_BASELINE_TAPS = 251
_ECG_BANDPASS_TAPS = 129
_ECG_INTEGRATION_TAPS = 54
_ECG_DERIVATIVE_KERNEL = np.array(
    [-1.0, -2.0, 0.0, 2.0, 1.0], dtype=np.float64) / 8.0
_ECG_BASELINE_KERNEL = (
    np.ones(_ECG_BASELINE_TAPS, dtype=np.float64) / _ECG_BASELINE_TAPS)
_ECG_INTEGRATION_KERNEL = np.ones(_ECG_INTEGRATION_TAPS, dtype=np.float64)
_ECG_REFRACTORY_SAMPLES = 72
_ECG_WINDOW = 90
_WAVELET_SCALES = np.linspace(2.0, 25.0, 24)
_WAVELET_T = np.arange(-36, 37)


def _make_bandpass_kernel():
    offset = (
        np.arange(_ECG_BANDPASS_TAPS, dtype=np.float64)
        - (_ECG_BANDPASS_TAPS - 1) / 2.0)
    low = 5.0 / _SAMPLE_RATE_HZ
    high = 15.0 / _SAMPLE_RATE_HZ
    kernel = (
        2.0 * high * np.sinc(2.0 * high * offset)
        - 2.0 * low * np.sinc(2.0 * low * offset))
    return kernel * np.hamming(_ECG_BANDPASS_TAPS)


_ECG_BANDPASS_KERNEL = _make_bandpass_kernel()

# Small bounded caches (one entry per vendored asset). They let downstream
# stages reuse decoded or filtered arrays without writing arrays into the
# payload, and they make repeated standalone calibration reps measure only the
# stage under test after warmup.
_IMAGE_CACHE = {}
_BLOB_CACHE = {}
_TOP8_CACHE = {}
_HELPER_NET = None
_DECODED_ECG_CACHE = {}
_SIGNAL_CACHE = {}
_PEAKS_CACHE = {}
_BEATS_CACHE = {}
_WAVELET_CACHE = {}


def _seed(inputData):
    value = inputData.get('seed', 0)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f'seed must be numeric, got {type(value).__name__}')
    return int(value)


# S50 DeFogTrafficONNX5 helpers


def _vision_path(seed):
    return VISION_IMAGES[seed % len(VISION_IMAGES)]


def _read_vision_image(path):
    raw = path.read_bytes()
    image = cv2.imdecode(
        np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f'could not decode image {path.name}')
    return image


def _image_path_for_payload(seed, inputData):
    name = inputData.get('s50_image')
    if name:
        path = VISION_DIR / str(name)
        if path in VISION_IMAGES:
            return path
    return _vision_path(seed)


def _cached_image_for_payload(seed, inputData):
    path = _image_path_for_payload(seed, inputData)
    image = _IMAGE_CACHE.get(path.name)
    if image is None:
        image = _read_vision_image(path)
        _IMAGE_CACHE[path.name] = image
    return path, image


def _build_tiles(image):
    mh, mw = image.shape[0] // 2, image.shape[1] // 2
    return [
        image,
        image[:mh + 32, :mw + 32],
        image[:mh + 32, max(0, mw - 32):],
        image[max(0, mh - 32):, :mw + 32],
        image[max(0, mh - 32):, max(0, mw - 32):],
    ]


def _blob_from_image(image):
    tiles = _build_tiles(image)
    return cv2.dnn.blobFromImages(
        tiles, 1.0 / 255.0, (224, 224), (0.485, 0.456, 0.406),
        swapRB=True, crop=False)


def _blob_for_payload(seed, inputData):
    path = _image_path_for_payload(seed, inputData)
    blob = _BLOB_CACHE.get(path.name)
    if blob is None:
        _path, image = _cached_image_for_payload(seed, inputData)
        blob = _blob_from_image(image)
        _BLOB_CACHE[path.name] = blob
    return path, blob


def _helper_net():
    global _HELPER_NET
    if _HELPER_NET is None:
        _HELPER_NET = cv2.dnn.readNetFromONNX(str(ONNX_PATH))
    return _HELPER_NET


def _top8_from_network(net, blob):
    ids = []
    logits = []
    for index in range(5):
        net.setInput(blob[index:index + 1])
        output = net.forward()[0]
        order = np.argsort(-output, kind='stable')[:8]
        ids.append([int(label) for label in order])
        logits.append([round(float(output[label]), 5) for label in order])
    return ids, logits


def _top8_for_payload(seed, inputData):
    if 's50_top8_ids' in inputData and 's50_top8_logits' in inputData:
        return inputData['s50_top8_ids'], inputData['s50_top8_logits']
    path, blob = _blob_for_payload(seed, inputData)
    cached = _TOP8_CACHE.get(path.name)
    if cached is None:
        cached = _top8_from_network(_helper_net(), blob)
        _TOP8_CACHE[path.name] = cached
    return cached


def _tile_regions(rows, cols):
    mh, mw = rows // 2, cols // 2
    return [
        (0, rows, 0, cols),
        (0, min(rows, mh + 32), 0, min(cols, mw + 32)),
        (0, min(rows, mh + 32), max(0, mw - 32), cols),
        (max(0, mh - 32), rows, 0, min(cols, mw + 32)),
        (max(0, mh - 32), rows, max(0, mw - 32), cols),
    ]


def _build_roi_boxes(rows, cols):
    boxes = []
    for r0, r1, c0, c1 in _tile_regions(rows, cols):
        region_h = max(1, r1 - r0)
        region_w = max(1, c1 - c0)
        box_w = min(64, region_w)
        box_h = min(64, region_h)
        for rank in range(8):
            x = c0 + (rank * 37) % max(1, region_w - box_w + 1)
            y = r0 + (rank * 23) % max(1, region_h - box_h + 1)
            boxes.append([float(x), float(y), float(box_w), float(box_h)])
    return boxes


class S50_decode_frame(BaseTask):
    def __init__(self):
        super().__init__(taskID=221, taskName='S50_decode_frame')

    def exec(self, inputData):
        seed = _seed(inputData)
        path = _vision_path(seed)
        image = _read_vision_image(path)
        _IMAGE_CACHE[path.name] = image
        inputData['s50_image'] = path.name
        inputData['s50_rows'] = int(image.shape[0])
        inputData['s50_cols'] = int(image.shape[1])
        inputData['s50_frame_sha'] = hashlib.sha256(
            image[::8, ::8].tobytes()).hexdigest()[:16]
        return inputData


class S50_letterbox_blob(BaseTask):
    def __init__(self):
        super().__init__(taskID=222, taskName='S50_letterbox_blob')

    def exec(self, inputData):
        seed = _seed(inputData)
        path, image = _cached_image_for_payload(seed, inputData)
        blob = _blob_from_image(image)
        _BLOB_CACHE[path.name] = blob
        inputData['s50_tiles'] = 5
        inputData['s50_blob_mean'] = round(float(blob.mean()), 6)
        return inputData


class S50_onnx_infer(BaseTask):
    def __init__(self):
        super().__init__(taskID=223, taskName='S50_onnx_infer')
        # Loaded once per task instance: a warm-pool container reuses it, a
        # cold-spawn pays the load once.
        self.net = cv2.dnn.readNetFromONNX(str(ONNX_PATH))

    def exec(self, inputData):
        seed = _seed(inputData)
        path, blob = _blob_for_payload(seed, inputData)
        ids, logits = _top8_from_network(self.net, blob)
        _TOP8_CACHE[path.name] = (ids, logits)
        inputData['s50_top8_ids'] = ids
        inputData['s50_top8_logits'] = logits
        return inputData


class S50_nms_associate(BaseTask):
    def __init__(self):
        super().__init__(taskID=224, taskName='S50_nms_associate')

    def exec(self, inputData):
        seed = _seed(inputData)
        ids, logits = _top8_for_payload(seed, inputData)
        scores = []
        classes = []
        for tile_logits in logits:
            values = np.asarray(tile_logits, dtype=np.float64)
            shifted = values - values.max()
            exps = np.exp(shifted)
            probs = exps / exps.sum()
            scores.extend(float(value) for value in probs)
        for tile_ids in ids:
            classes.extend(int(label) for label in tile_ids)
        if 's50_rows' in inputData and 's50_cols' in inputData:
            rows = int(inputData['s50_rows'])
            cols = int(inputData['s50_cols'])
        else:
            _path, image = _cached_image_for_payload(seed, inputData)
            rows, cols = int(image.shape[0]), int(image.shape[1])
        boxes = _build_roi_boxes(rows, cols)
        kept = cv2.dnn.NMSBoxes(boxes, scores, 0.05, 0.45)
        kept_array = np.asarray(kept)
        kept_count = int(kept_array.size)
        best_flat = int(np.argmax(np.asarray(scores, dtype=np.float64)))
        inputData['top_class'] = int(classes[best_flat])
        inputData['score'] = round(float(scores[best_flat]), 5)
        inputData['detections'] = int(kept_count)
        return inputData


class S50_emit_alert(BaseTask):
    def __init__(self):
        super().__init__(taskID=225, taskName='S50_emit_alert')

    def exec(self, inputData):
        seed = _seed(inputData)
        alert_str = json.dumps({
            'seed': seed,
            'image': inputData.get('s50_image', ''),
            'top_class': inputData.get('top_class', 0),
            'detections': inputData.get('detections', 1),
        }, sort_keys=True)
        inputData['alert'] = alert_str
        inputData['sha256'] = hashlib.sha256(
            alert_str.encode()).hexdigest()[:16]
        return inputData


# S51 PhysioNetMITBIH6 helpers


def _ecg_path_for_payload(seed, inputData):
    name = inputData.get('s51_record')
    if name:
        path = ECG_DIR / f'{name}.dat'
        if path in ECG_RECORDS:
            return path
    return ECG_RECORDS[seed % len(ECG_RECORDS)]


def _read_ecg_record(path):
    raw = path.read_bytes()
    data = np.frombuffer(raw, dtype=np.uint8)
    usable = (data.size // 3) * 3
    triples = data[:usable].reshape(-1, 3)
    b0 = triples[:, 0].astype(np.int32)
    b1 = triples[:, 1].astype(np.int32)
    b2 = triples[:, 2].astype(np.int32)
    lead0 = ((b0 | ((b1 & 0x0F) << 8)) - 1024) / 200.0
    lead1 = ((b2 | ((b1 & 0xF0) << 4)) - 1024) / 200.0
    return lead0, lead1


def _decoded_for_payload(seed, inputData):
    path = _ecg_path_for_payload(seed, inputData)
    decoded = _DECODED_ECG_CACHE.get(path.stem)
    if decoded is None:
        decoded = _read_ecg_record(path)
        _DECODED_ECG_CACHE[path.stem] = decoded
    return path, decoded


def _filter_lead(lead):
    baseline = np.convolve(lead, _ECG_BASELINE_KERNEL, mode='same')
    detrended = lead - baseline
    return np.convolve(detrended, _ECG_BANDPASS_KERNEL, mode='same')


def _qrs_energy(lead):
    derivative = np.convolve(
        lead, _ECG_DERIVATIVE_KERNEL, mode='same')
    squared = derivative * derivative
    return np.convolve(
        squared, _ECG_INTEGRATION_KERNEL, mode='same')


def _filter_signals(mv0, mv1):
    bp0 = _filter_lead(mv0)
    bp1 = _filter_lead(mv1)
    mwi = 0.5 * (_qrs_energy(bp0) + _qrs_energy(bp1))
    return bp0, bp1, mwi


def _signal_for_payload(seed, inputData):
    path = _ecg_path_for_payload(seed, inputData)
    cached = _SIGNAL_CACHE.get(path.stem)
    if cached is not None:
        return path, cached
    path, (mv0, mv1) = _decoded_for_payload(seed, inputData)
    bp0, bp1, mwi = _filter_signals(mv0, mv1)
    _SIGNAL_CACHE[path.stem] = (bp0, bp1, mwi)
    return path, (bp0, bp1, mwi)


def _detect_peaks(mwi):
    threshold = float(np.mean(mwi) + 0.85 * np.std(mwi))
    if mwi.size < 3:
        return [], threshold
    local_max = (
        (mwi[1:-1] > mwi[:-2])
        & (mwi[1:-1] >= mwi[2:])
        & (mwi[1:-1] > threshold))
    candidates = np.flatnonzero(local_max) + 1
    peaks = []
    for candidate in candidates:
        position = int(candidate)
        if not peaks or position - peaks[-1] >= _ECG_REFRACTORY_SAMPLES:
            peaks.append(position)
        elif mwi[position] > mwi[peaks[-1]]:
            peaks[-1] = position
    return peaks, threshold


def _segment_beats(bp0, bp1, peaks):
    if not peaks:
        return np.zeros((0, 2, 2 * _ECG_WINDOW), dtype=np.float64)
    centers = np.asarray(peaks, dtype=np.int64)
    offsets = np.arange(-_ECG_WINDOW, _ECG_WINDOW, dtype=np.int64)
    indices = centers[:, None] + offsets[None, :]
    return np.stack((bp0[indices], bp1[indices]), axis=1)


def _beats_for_payload(seed, inputData):
    path = _ecg_path_for_payload(seed, inputData)
    stem = path.stem
    peaks_in = inputData.get('s51_peaks')
    if peaks_in is not None:
        peaks = [int(position) for position in peaks_in]
    else:
        cached_peaks = _PEAKS_CACHE.get(stem)
        if cached_peaks is not None:
            peaks = cached_peaks
        else:
            _path, (bp0, bp1, mwi) = _signal_for_payload(seed, inputData)
            raw_peaks, _threshold = _detect_peaks(mwi)
            peaks = [
                int(position) for position in raw_peaks
                if _ECG_WINDOW <= position < bp0.size - _ECG_WINDOW
            ]
            _PEAKS_CACHE[stem] = peaks
    key = (stem, tuple(peaks))
    beats = _BEATS_CACHE.get(key)
    if beats is None:
        _path, (bp0, bp1, _mwi) = _signal_for_payload(seed, inputData)
        beats = _segment_beats(bp0, bp1, peaks)
        _BEATS_CACHE[key] = beats
    return path, peaks, beats


def _wavelet_features(beats):
    n_beats, n_leads, n_samples = beats.shape
    features = np.zeros(
        (n_beats, n_leads, _WAVELET_SCALES.size), dtype=np.float64)
    if n_beats == 0:
        return features
    full_length = n_samples + _WAVELET_T.size - 1
    nfft = 1 << int(np.ceil(np.log2(full_length)))
    spectra = np.fft.rfft(beats, n=nfft, axis=-1)
    start = (full_length - n_samples) // 2
    for index, scale in enumerate(_WAVELET_SCALES):
        t = _WAVELET_T / float(scale)
        psi = (1.0 - t * t) * np.exp(-0.5 * t * t)
        kernel_spectrum = np.fft.rfft(psi, n=nfft)
        conv = np.fft.irfft(
            spectra * kernel_spectrum[None, None, :], n=nfft, axis=-1)
        same = conv[..., start:start + n_samples]
        features[:, :, index] = np.mean(same * same, axis=-1)
    return features


class S51_decode_mit212(BaseTask):
    def __init__(self):
        super().__init__(taskID=231, taskName='S51_decode_mit212')

    def exec(self, inputData):
        seed = _seed(inputData)
        path = _ecg_path_for_payload(seed, inputData)
        mv0, mv1 = _read_ecg_record(path)
        _DECODED_ECG_CACHE[path.stem] = (mv0, mv1)
        inputData['s51_record'] = path.stem
        inputData['s51_samples'] = int(mv0.size)
        inputData['s51_lead0_std'] = round(float(np.std(mv0)), 5)
        return inputData


class S51_bandpass_qrs(BaseTask):
    def __init__(self):
        super().__init__(taskID=232, taskName='S51_bandpass_qrs')

    def exec(self, inputData):
        seed = _seed(inputData)
        path, (mv0, mv1) = _decoded_for_payload(seed, inputData)
        bp0 = _filter_lead(mv0)
        bp1 = _filter_lead(mv1)
        mwi = 0.5 * (_qrs_energy(bp0) + _qrs_energy(bp1))
        _SIGNAL_CACHE[path.stem] = (bp0, bp1, mwi)
        inputData['s51_mwi_mean'] = round(float(np.mean(mwi)), 6)
        inputData['s51_mwi_max'] = round(float(np.max(mwi)), 6)
        return inputData


class S51_rpeak_segment(BaseTask):
    def __init__(self):
        super().__init__(taskID=233, taskName='S51_rpeak_segment')

    def exec(self, inputData):
        seed = _seed(inputData)
        path, (bp0, bp1, mwi) = _signal_for_payload(seed, inputData)
        raw_peaks, _threshold = _detect_peaks(mwi)
        valid_peaks = [
            int(position) for position in raw_peaks
            if _ECG_WINDOW <= position < bp0.size - _ECG_WINDOW
        ]
        beats = _segment_beats(bp0, bp1, valid_peaks)
        _PEAKS_CACHE[path.stem] = valid_peaks
        _BEATS_CACHE[(path.stem, tuple(valid_peaks))] = beats
        inputData['s51_peaks'] = valid_peaks
        inputData['beats'] = int(len(valid_peaks))
        return inputData


class S51_hrv_morphology(BaseTask):
    def __init__(self):
        super().__init__(taskID=234, taskName='S51_hrv_morphology')

    def exec(self, inputData):
        seed = _seed(inputData)
        path, peaks, beats = _beats_for_payload(seed, inputData)
        if len(peaks) >= 2:
            rr = (
                np.diff(np.asarray(peaks, dtype=np.float64))
                * 1000.0 / _SAMPLE_RATE_HZ)
            sdnn = float(np.std(rr))
        else:
            rr = np.zeros(0, dtype=np.float64)
            sdnn = 0.0
        if rr.size >= 2:
            differences = np.diff(rr)
            rmssd = float(np.sqrt(np.mean(differences * differences)))
            pnn50 = float(np.mean(np.abs(differences) > 50.0))
        else:
            rmssd = 0.0
            pnn50 = 0.0
        w_feats = _wavelet_features(beats)
        _WAVELET_CACHE[(path.stem, tuple(peaks))] = w_feats
        inputData['s51_sdnn_ms'] = round(sdnn, 4)
        inputData['s51_rmssd_ms'] = round(rmssd, 4)
        inputData['s51_pnn50'] = round(pnn50, 4)
        inputData['s51_wavelet_energy'] = round(
            float(np.mean(w_feats)) if w_feats.size else 0.0, 6)
        return inputData


class S51_arrhythmia_score(BaseTask):
    def __init__(self):
        super().__init__(taskID=235, taskName='S51_arrhythmia_score')

    def exec(self, inputData):
        seed = _seed(inputData)
        path, peaks, beats = _beats_for_payload(seed, inputData)
        key = (path.stem, tuple(peaks))
        w_feats = _WAVELET_CACHE.get(key)
        if w_feats is None:
            w_feats = _wavelet_features(beats)
            _WAVELET_CACHE[key] = w_feats
        n_beats = beats.shape[0]
        if n_beats == 0:
            ectopic_count = 0
            mean_med_sim = 0.0
        else:
            lead0 = beats[:, 0, :]
            centered = lead0 - lead0.mean(axis=1, keepdims=True)
            norms = np.linalg.norm(centered, axis=1, keepdims=True)
            normalized = centered / np.maximum(norms, 1e-12)
            correlation = normalized @ normalized.T
            if n_beats > 1:
                off_diagonal = correlation.copy()
                np.fill_diagonal(off_diagonal, np.nan)
                med_sim = np.nanmedian(off_diagonal, axis=1)
            else:
                med_sim = np.ones(n_beats, dtype=np.float64)
            features = w_feats.mean(axis=1)
            if n_beats > 1:
                centered_features = features - features.mean(axis=0)
                covariance = np.atleast_2d(
                    np.cov(centered_features, rowvar=False))
                regularized = covariance + 1e-3 * np.eye(
                    covariance.shape[0], dtype=np.float64)
                try:
                    inverse = np.linalg.inv(regularized)
                except np.linalg.LinAlgError:
                    inverse = np.linalg.pinv(regularized)
                quadratic = np.einsum(
                    'ij,jk,ik->i', centered_features, inverse,
                    centered_features)
                mahal = np.sqrt(np.maximum(quadratic, 0.0))
            else:
                mahal = np.zeros(n_beats, dtype=np.float64)
            ectopic_count = int(
                np.sum((med_sim < 0.72) | (mahal > 36.0)))
            mean_med_sim = float(np.mean(med_sim))
        inputData['ectopic'] = int(ectopic_count)
        inputData['score'] = round(float(mean_med_sim), 5)
        return inputData


class S51_clinical_alert(BaseTask):
    def __init__(self):
        super().__init__(taskID=236, taskName='S51_clinical_alert')

    def exec(self, inputData):
        _seed(inputData)
        alert_str = json.dumps({
            'record': inputData.get('s51_record', ''),
            'beats': inputData.get('beats', 0),
            'ectopic': inputData.get('ectopic', 0),
            'sdnn_ms': inputData.get('s51_sdnn_ms', 0.0),
        }, sort_keys=True)
        inputData['alert'] = alert_str
        inputData['records'] = 1
        return inputData
