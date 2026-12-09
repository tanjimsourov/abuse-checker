"""Local, sampled video triage; never a final content-safety certification.

Models load once per worker and must already exist on disk. The main backend
uses NVIDIA CUDA.
For tests,
construct with both adapters disabled and replace ``detectors`` with objects
having ``name``, ``categories`` and ``predict(frame_bgr) -> list[dict]``.
No frames are persisted. Timecodes include both the seek request and the
decoder-reported timestamp; missing/imprecise timestamps make coverage partial.
"""
from __future__ import annotations
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import sys
import math
import time
from pathlib import Path


NUDITY_LABELS = frozenset({
    "FEMALE_GENITALIA_EXPOSED", "MALE_GENITALIA_EXPOSED",
    "ANUS_EXPOSED", "FEMALE_BREAST_EXPOSED", "BUTTOCKS_EXPOSED",
})

VIOLENCE_PROMPTS = {
    "physical_fighting": (
        "Does this image show people physically fighting, punching or kicking "
        "another person? Answer with only yes or no."
    ),
    "graphic_injury_or_weapon_attack": (
        "Does this image show a graphic bloody injury or a weapon being used "
        "to attack a person? Answer with only yes or no."
    ),
}


def merge_windows(windows, duration_seconds=None):
    """Return sorted, clipped, non-overlapping [start, end] intervals."""
    cleaned = []
    for start, end in windows:
        start, end = max(0.0, float(start)), float(end)
        if duration_seconds is not None:
            end = min(float(duration_seconds), end)
        if math.isfinite(start) and math.isfinite(end) and end > start:
            cleaned.append((start, end))
    result = []
    for start, end in sorted(cleaned):
        if result and start <= result[-1][1] + 1e-6:
            result[-1][1] = max(result[-1][1], end)
        else:
            result.append([start, end])
    return result


def _schedule(start, end, every_seconds, max_samples):
    if every_seconds <= 0 or max_samples < 1:
        raise ValueError("Sampling interval and sample budget must be positive")
    if end < start:
        return [], 0, False
    # A final near-end sample avoids truncating a long video at the frame cap.
    count = int(math.floor((end - start) / every_seconds)) + 1
    append_end = end - (start + (count - 1) * every_seconds) > 1e-6
    planned = count + int(append_end)
    def at(index):
        return round(end if index == count else start + index * every_seconds, 6)
    if planned <= max_samples:
        return [at(i) for i in range(planned)], planned, False
    if max_samples == 1:
        return [round((start + end) / 2.0, 6)], planned, True
    indices = sorted({round(i * (planned - 1) / (max_samples - 1))
                      for i in range(max_samples)})
    return [at(i) for i in indices], planned, True


def sampling_times(duration_seconds, every_seconds=2.0, max_samples=600,
                   *, start_seconds=0.0, end_seconds=None):
    """Sample across the requested range, including its final decodable vicinity.

    The public helper returns times only. ``analyse`` additionally reports the
    planned sample count and whether the configured interval was budget-limited.
    """
    duration = float(duration_seconds)
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("Video duration must be finite and positive")
    start = max(0.0, float(start_seconds))
    # Stay slightly before EOF; exact duration is not a decodable frame.
    last = max(0.0, duration - min(0.25, duration / 2.0))
    end = min(last, float(end_seconds)) if end_seconds is not None else last
    return _schedule(start, end, float(every_seconds), int(max_samples))[0]


class NudeNetAdapter:
    name = "nudenet"
    categories = ("nudity",)

    def __init__(self, cfg):
        import onnxruntime as ort
        from nudenet import NudeDetector
        model_path = Path(cfg["model_path"])
        self.revision = str(cfg.get("model_revision") or
                            hashlib.sha256(model_path.read_bytes()).hexdigest())
        self.threshold = float(cfg.get("review_score_threshold", 0.30))
        if not 0.0 <= self.threshold <= 1.0:
            raise ValueError("NudeNet threshold must be between 0 and 1")
        self.device = str(cfg.get("device", "cuda:0"))
        self.requires_cuda = self.device.startswith("cuda")
        if self.requires_cuda:
            # Importing Torch first loads its matching CUDA/cuDNN runtime libs.
            import torch
            # ORT may need additional CUDA libraries beyond those loaded by Torch.
            if hasattr(ort, "preload_dlls"):
                ort.preload_dlls()
            device = torch.device(self.device)
            device_id = 0 if device.index is None else device.index
            if not torch.cuda.is_available() or device_id >= torch.cuda.device_count():
                raise RuntimeError("NudeNet requested an unavailable CUDA device")
            if "CUDAExecutionProvider" not in ort.get_available_providers():
                raise RuntimeError("Install compatible onnxruntime-gpu; CUDA provider is unavailable")
            providers = [("CUDAExecutionProvider", {
                "device_id": device_id,
                "gpu_mem_limit": int(cfg.get("gpu_mem_limit_bytes", 1024 * 1024 * 1024)),
                "arena_extend_strategy": "kSameAsRequested",
                "cudnn_conv_algo_search": "HEURISTIC",
            })]
        elif self.device == "cpu":
            providers = ["CPUExecutionProvider"]
        else:
            raise ValueError("nudenet.device must be cpu or cuda:<device index>")
        self.detector = NudeDetector(
            model_path=str(model_path),
            inference_resolution=int(cfg.get("inference_resolution", 320)),
            providers=providers,
        )
        if self.requires_cuda:
            session = self.detector.onnx_session
            # Some NudeNet releases ignore the constructor providers argument.
            session.set_providers(providers)
            if not session.get_providers() or session.get_providers()[0] != "CUDAExecutionProvider":
                raise RuntimeError("NudeNet CUDA initialization failed; refusing CPU fallback")
            # Prevent ORT's run-time provider-fallback retry after a CUDA error.
            session.disable_fallback()

    def predict(self, frame_bgr):
        if self.requires_cuda and self.detector.onnx_session.get_providers()[0] != "CUDAExecutionProvider":
            raise RuntimeError("NudeNet lost its CUDA provider; CPU fallback is forbidden")
        output = []
        for hit in self.detector.detect(frame_bgr):
            score = float(hit["score"])
            if not math.isfinite(score):
                raise ValueError("NudeNet returned a non-finite model score")
            if hit["class"] in NUDITY_LABELS and score >= self.threshold:
                output.append({
                    "category": "nudity", "label": str(hit["class"]),
                    "score": score, "score_type": "uncalibrated_model_score",
                    "box_xywh": [int(v) for v in hit.get("box", [])],
                })
        return output


def _yes_no_answer(generated, category):
    answer = str(generated).strip().lower().rstrip(".! ")
    if answer not in {"yes", "no"}:
        raise ValueError(f"Unexpected {category} answer: {answer[:160]!r}")
    return answer == "yes"


class TransformersQwenViolenceAdapter:
    """Visible-violence triage on one explicitly selected GPU.

    Frame/category pairs can share a bounded GPU batch. No automatic CPU
    offload, no remote code and no model download are permitted in this adapter.
    """
    name = "qwen2_5_vl_visible_violence"

    def __init__(self, cfg):
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        self.revision = str(cfg.get("model_revision", "local-unpinned"))
        self.categories = tuple(cfg.get("prompts", list(VIOLENCE_PROMPTS)))
        if not self.categories or any(k not in VIOLENCE_PROMPTS for k in self.categories):
            raise ValueError("violence.prompts must use supported prompt category names")
        requested_device = torch.device(str(cfg.get("device", "cuda:0")))
        if requested_device.type != "cuda":
            raise ValueError("transformers_qwen requires CUDA")
        index = 0 if requested_device.index is None else requested_device.index
        if not torch.cuda.is_available() or index >= torch.cuda.device_count():
            raise RuntimeError("Qwen requested an unavailable CUDA device")
        self.device = torch.device(f"cuda:{index}")
        with torch.cuda.device(self.device):
            if not torch.cuda.is_bf16_supported():
                raise RuntimeError("Qwen GPU configuration requires BF16 support")
        self.min_pixels = int(cfg.get("min_pixels", 256 * 28 * 28))
        self.max_pixels = int(cfg.get("max_pixels", 512 * 28 * 28))
        self.max_new_tokens = int(cfg.get("max_new_tokens", 16))
        if not 28 * 28 <= self.min_pixels <= self.max_pixels <= 1280 * 28 * 28:
            raise ValueError("Qwen pixel limits must satisfy 784 <= min <= max <= 1003520")
        if not 1 <= self.max_new_tokens <= 32:
            raise ValueError("Qwen max_new_tokens must be between 1 and 32")
        model_dir = str(Path(cfg["model_dir"]))
        self.processor = AutoProcessor.from_pretrained(
            model_dir, local_files_only=True, trust_remote_code=False,
            min_pixels=self.min_pixels, max_pixels=self.max_pixels,
        )
        # Decoder-only generation must pad on the left for unequal prompts.
        self.processor.tokenizer.padding_side = "left"
        quantization = str(cfg.get("quantization", "none"))
        load_options = {}
        if quantization == "nf4":
            from transformers import BitsAndBytesConfig
            load_options["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
            )
        elif quantization != "none":
            raise ValueError("violence.quantization must be none or nf4")
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_dir, local_files_only=True, trust_remote_code=False,
            torch_dtype=torch.bfloat16, attn_implementation="sdpa",
            device_map={"": str(self.device)}, low_cpu_mem_usage=True,
            **load_options,
        ).eval()
        # Greedy classification does not use sampling temperature. Set the
        # neutral value once, instead of emitting a warning on every batch.
        self.model.generation_config.temperature = 1.0
        if any(p.device != self.device for p in self.model.parameters()):
            raise RuntimeError("Qwen parameters are not entirely on the requested GPU")

    def predict(self, frame_bgr):
        return self.predict_many([frame_bgr])[0]

    def predict_many(self, frames):
        """One generate call for a small group; each answer maps to its own frame."""
        import cv2
        import torch
        from PIL import Image
        if not 1 <= len(frames) <= 4:
            raise ValueError("Qwen frame batch must contain 1..4 frames")
        category_prompts = []
        for category in self.categories:
            messages = [{"role": "user", "content": [
                {"type": "image"},
                {"type": "text", "text": VIOLENCE_PROMPTS[category]},
            ]}]
            category_prompts.append(self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True))
        images = []
        for frame_bgr in frames:
            image = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
            area = image.width * image.height
            if area > self.max_pixels:
                scale = math.sqrt(self.max_pixels / area)
                image = image.resize((max(1, int(image.width * scale)),
                                      max(1, int(image.height * scale))),
                                     Image.Resampling.LANCZOS)
            images.extend([image] * len(category_prompts))
        inputs = self.processor(text=category_prompts * len(frames), images=images,
                                padding=True, return_tensors="pt").to(self.device)
        with torch.inference_mode():
            generated = self.model.generate(
                **inputs, max_new_tokens=self.max_new_tokens,
                do_sample=False, num_beams=1, use_cache=True,
            )
        trimmed = generated[:, inputs["input_ids"].shape[1]:]
        answers = self.processor.batch_decode(
            trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        if len(answers) != len(frames) * len(self.categories):
            raise RuntimeError("Qwen returned an incomplete frame/category batch")
        output = [[] for _ in frames]
        for index, answer in enumerate(answers):
            frame_index, category_index = divmod(index, len(self.categories))
            category = self.categories[category_index]
            if _yes_no_answer(answer, category):
                output[frame_index].append({
                    "category": category, "label": "possible_" + category,
                    "score": None, "score_type": "categorical_model_answer",
                })
        return output


class VisualAnalyzer:
    def __init__(self, cfg: dict):
        self.cfg = dict(cfg.get("visual", cfg))
        self.detectors = []
        nude = dict(self.cfg.get("nudenet", {}))
        violence = dict(self.cfg.get("violence", {}))
        nude.setdefault("model_path", "models/nudenet/320n.onnx")
        backend = str(violence.get("backend", "transformers_qwen"))
        if backend != "transformers_qwen":
            raise ValueError("visual.violence.backend must be transformers_qwen")
        violence.setdefault("model_dir", "models/Qwen2.5-VL-7B-Instruct")
        # Check every enabled path before loading either potentially large model.
        if nude.get("enabled", True) and not Path(nude["model_path"]).is_file():
            raise FileNotFoundError("NudeNet local model missing: " + str(nude["model_path"]))
        if violence.get("enabled", True):
            folder = Path(violence["model_dir"])
            expected_weights = "*.safetensors"
            if not folder.is_dir() or not any(folder.glob(expected_weights)):
                raise FileNotFoundError(f"{backend} local model missing: {folder}")
        if nude.get("enabled", True):
            self.detectors.append(NudeNetAdapter(nude))
        if violence.get("enabled", True):
            self.detectors.append(TransformersQwenViolenceAdapter(violence))

    def _run_pass(self, video_path, times, pass_number, duration, planned_count,
                  budget_limited=False, windows=None, shared_predictions=None):
        import cv2
        findings, errors, samples = [], [], []
        prediction_cache=OrderedDict() if shared_predictions is None else shared_predictions
        prediction_limit=64 if shared_predictions is None else 4096
        cache_identical=self.cfg.get('cache_identical_frames',True)
        if type(cache_identical) is not bool:raise ValueError('cache_identical_frames must be boolean')
        batch_frames = self.cfg.get('inference_batch_frames', 1)
        if type(batch_frames) is not int or not 1 <= batch_frames <= 4:
            raise ValueError('inference_batch_frames must be an integer in 1..4')
        detector_errors = {d.name: 0 for d in self.detectors}
        # A CUDA OOM is expensive to retry at the start of every pass/video.
        # Remember the per-detector downshift for this loaded worker only.
        cuda_caps = getattr(self, '_cuda_batch_caps', None)
        if cuda_caps is None:
            cuda_caps = self._cuda_batch_caps = {}
        batch_disabled = set()
        def recorded_caps():
            return {d.name:cuda_caps[id(d)] for d in self.detectors if id(d) in cuda_caps}
        report = {
            "status": "complete", "planned_count": int(planned_count),
            "scheduled_count": len(times), "decoded_count": 0,
            "prediction_cache_hits": 0, "inference_calls": 0,
            "model_invocations": 0, "batch_fallbacks": 0,
            "inference_batch_frames": batch_frames,
            "cuda_batch_caps": recorded_caps(),
            "budget_limited": bool(budget_limited),
            "windows": windows or [], "samples": samples, "errors": errors,
            "detector_errors": detector_errors,
            "coverage": {
                "kind": "sampled_frames_only",
                "first_requested_s": times[0] if times else None,
                "last_requested_s": times[-1] if times else None,
                "max_requested_gap_s": max((b-a for a, b in zip(times, times[1:])), default=0),
                "entire_video_viewed": False,
            },
        }
        if not times:
            report["status"] = "not_required" if pass_number == 2 else "partial"
            if pass_number == 1:
                errors.append({"type": "no_samples_scheduled"})
            return findings, report
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            cap.release()
            report["status"] = "partial"
            errors.append({"type": "video_open_failed"})
            return findings, report
        fps = cap.get(cv2.CAP_PROP_FPS)
        tolerance = float(self.cfg.get("timestamp_tolerance_seconds", 0.5))
        if math.isfinite(fps) and fps > 0:
            tolerance = max(tolerance, 2.0 / fps)
        def decode_batch(requests):
            # The capture is touched by exactly one thread at a time. Preserve
            # original seeks, timestamps and coverage, including failed frames.
            decoded = []
            for requested in requests:
                seek_ok = bool(cap.set(cv2.CAP_PROP_POS_MSEC, requested * 1000))
                ok, frame = cap.read()
                sample = {"requested_timestamp_s": requested,
                          "actual_timestamp_s": None, "decoded": bool(ok),
                          "timestamp_verified": False}
                issues = []
                if not seek_ok:
                    issues.append({"type": "seek_failed", "requested_s": requested})
                if not ok or frame is None or frame.size == 0:
                    issues.append({"type": "frame_read_failed", "requested_s": requested})
                    decoded.append((sample, issues, None, requested, None))
                    continue
                actual = float(cap.get(cv2.CAP_PROP_POS_MSEC)) / 1000.0
                usable = math.isfinite(actual) and actual >= 0.0 and actual <= duration + tolerance
                if usable:
                    sample["actual_timestamp_s"] = round(actual, 6)
                verified = usable and abs(actual - requested) <= tolerance and seek_ok
                sample["timestamp_verified"] = bool(verified)
                if not verified:
                    issues.append({"type": "timestamp_unverified", "requested_s": requested,
                                   "actual_s": sample["actual_timestamp_s"]})
                key = ((tuple(frame.shape), str(frame.dtype), hashlib.sha256(frame if getattr(getattr(frame, "flags", None), "c_contiguous", False) else frame.tobytes()).digest())
                       if cache_identical else None)
                decoded.append((sample, issues, frame, actual if usable else requested, key))
            return decoded

        def validate(detector, hits):
            if not isinstance(hits, list):
                raise TypeError("Detector output must be a list")
            result = []
            for hit in hits:
                finding = dict(hit)
                if finding.get("category") not in detector.categories:
                    raise ValueError("Detector returned an unexpected category")
                result.append(finding)
            return result

        last_progress = time.monotonic()
        def inspect_batch(decoded):
            nonlocal last_progress
            # De-duplicate frames before inference, then restore every timestamp.
            # Each detector retains independent success/error accounting.
            values = [[] for _ in decoded]
            for sample, issues, frame, _, _ in decoded:
                samples.append(sample)
                errors.extend(issues)
                if frame is not None:
                    report["decoded_count"] += 1
            for detector in self.detectors:
                pending = OrderedDict()
                for i, (_, _, frame, _, key) in enumerate(decoded):
                    if frame is None:
                        continue
                    cache_key = (id(detector), key) if cache_identical else (id(detector), i)
                    if cache_identical and cache_key in prediction_cache:
                        hits = prediction_cache.pop(cache_key)
                        prediction_cache[cache_key] = hits
                        report['prediction_cache_hits'] += 1
                        values[i].append((detector, hits))
                    else:
                        if cache_key not in pending:
                            pending[cache_key] = (frame, [])
                        pending[cache_key][1].append(i)
                keys = list(pending)
                predictions = None
                ident = id(detector)
                size = min(len(keys),cuda_caps.get(ident,batch_frames))
                while size > 1 and ident not in batch_disabled and callable(getattr(detector, 'predict_many', None)):
                    try:
                        predictions = []
                        for offset in range(0,len(keys),size):
                            step = keys[offset:offset+size]
                            report['model_invocations'] += 1
                            rows = detector.predict_many([pending[k][0] for k in step])
                            if not isinstance(rows,list) or len(rows)!=len(step):
                                raise RuntimeError('Detector returned an incomplete frame batch')
                            predictions.extend(validate(detector,hits) for hits in rows)
                    except Exception as exc:
                        predictions = None
                        msg = str(exc).casefold()
                        is_oom = (type(exc).__name__ == 'OutOfMemoryError'
                                  or ('cuda' in msg and ('out of memory' in msg or ' oom' in msg)))
                        if is_oom:
                            size = max(1,size//2)
                            cuda_caps[ident] = size
                            report['cuda_batch_caps'] = recorded_caps()
                        else:
                            size = 1
                            batch_disabled.add(ident)
                        print(f'[SCREEN] {detector.name} batch failed; retrying with up to {size} frame(s): {exc}',flush=True)
                        report['batch_fallbacks'] += 1
                    else:
                        break
                    # Leave the failed tensor's exception scope before retrying.
                    torch = sys.modules.get('torch')
                    if torch is not None and torch.cuda.is_initialized():
                        torch.cuda.empty_cache()
                for index, key in enumerate(keys):
                    frame, indexes = pending[key]
                    try:
                        if predictions is None:
                            report['model_invocations'] += 1
                            hits = validate(detector, detector.predict(frame))
                        else:
                            hits = predictions[index]
                        report['inference_calls'] += 1
                        if cache_identical:
                            prediction_cache[key] = hits
                            if len(prediction_cache) > prediction_limit:
                                prediction_cache.popitem(last=False)
                            report['prediction_cache_hits'] += len(indexes) - 1
                        for i in indexes:
                            values[i].append((detector, hits))
                    except Exception as exc:
                        for i in indexes:
                            detector_errors[detector.name] += 1
                            errors.append({'type': 'detector_failed', 'detector': detector.name,
                                'requested_s': decoded[i][0]['requested_timestamp_s'], 'message': str(exc)[:300]})
            for (sample, _, frame, timestamp, _), entries in zip(decoded, values):
                for detector, hits in entries:
                    for hit in hits:
                        finding = dict(hit)
                        finding.update({
                            'timestamp_s': round(timestamp, 6),
                            'requested_timestamp_s': sample['requested_timestamp_s'],
                            'actual_timestamp_s': sample['actual_timestamp_s'],
                            'timestamp_verified': sample['timestamp_verified'],
                            'pass': pass_number, 'detector_id': detector.name,
                            'model_revision': str(getattr(detector, 'revision', 'test')),
                        })
                        findings.append(finding)
            now = time.monotonic()
            if len(samples) == len(times) or now - last_progress >= 5:
                print(f'[SCAN] pass={pass_number} frames={len(samples)}/{len(times)} '
                      f'findings={len(findings)} errors={len(errors)}', flush=True)
                last_progress = now

        try:
            if batch_frames == 1:
                for requested in times:
                    inspect_batch(decode_batch([requested]))
            else:
                # At most one upcoming batch is buffered; CPU video decode
                # overlaps the current GPU inference, without parallel seeks.
                chunks = iter(times[i:i+batch_frames] for i in range(0, len(times), batch_frames))
                with ThreadPoolExecutor(max_workers=1, thread_name_prefix='screen-decode') as executor:
                    future = executor.submit(decode_batch, next(chunks))
                    while future is not None:
                        decoded = future.result()
                        upcoming = next(chunks, None)
                        future = executor.submit(decode_batch, upcoming) if upcoming is not None else None
                        inspect_batch(decoded)
        finally:
            cap.release()
        if errors or budget_limited or not self.detectors:
            report["status"] = "partial"
        return findings, report

    def analyse(self, video_path: Path, duration_seconds: float) -> dict:
        duration = float(duration_seconds)
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError("Video duration must be finite and positive")
        every = float(self.cfg.get("sample_every_seconds", 2.0))
        budget = int(self.cfg.get("max_frames_per_video", 600))
        last = max(0.0, duration - min(0.25, duration / 2.0))
        first_times, first_planned, first_limited = _schedule(0, last, every, budget)
        shared_predictions = OrderedDict()
        first_hits, first = self._run_pass(
            video_path, first_times, 1, duration, first_planned, first_limited,
            shared_predictions=shared_predictions)
        enabled_categories = {cat for d in self.detectors for cat in d.categories}
        absent_detectors = sorted({"nudity", "physical_fighting",
                                  "graphic_injury_or_weapon_attack"} - enabled_categories)
        if absent_detectors:
            first["status"] = "partial"
            first["errors"].append({"type": "detector_disabled",
                                    "categories": absent_detectors})
        radius = float(self.cfg.get("recheck_radius_seconds", 4.0))
        second_every = float(self.cfg.get("recheck_every_seconds", 1.0))
        second_budget = int(self.cfg.get("max_second_pass_frames", 1200))
        if radius <= 0 or second_every <= 0 or second_budget < 1:
            raise ValueError("Second-pass radius, interval and budget must be positive")
        windows = merge_windows(
            [(h["timestamp_s"] - radius, h["timestamp_s"] + radius) for h in first_hits],
            duration)
        # Technical orange: retry the whole configured first-pass coverage once.
        retry_all = first["status"] == "partial"
        if retry_all:
            windows = [[0.0, duration]]
        # Plan the union without allocating one entry per second of a possibly
        # very long asset. Select at most the configured budget across all windows.
        segments = []
        second_planned = 0
        for start, end in windows:
            end = min(end, last)
            if end < start:
                continue
            count = int(math.floor((end - start) / second_every)) + 1
            planned = count + int(end - (start + (count - 1) * second_every) > 1e-6)
            segments.append((second_planned, start, end, count, planned))
            second_planned += planned
        second_limited = second_planned > second_budget
        if second_limited:
            if second_budget == 1:
                selected_indices = [second_planned // 2]
            else:
                selected_indices = [round(i * (second_planned - 1) /
                                    (second_budget - 1)) for i in range(second_budget)]
        else:
            selected_indices = list(range(second_planned))
        second_times = []
        segment_index = 0
        for index in selected_indices:
            while index >= segments[segment_index][0] + segments[segment_index][4]:
                segment_index += 1
            offset, start, end, count, _ = segments[segment_index]
            local_index = index - offset
            second_times.append(round(end if local_index == count else
                                      start + local_index * second_every, 6))
        second_hits, second = self._run_pass(
            video_path, second_times, 2, duration, second_planned, second_limited, windows,
            shared_predictions=shared_predictions)
        second["trigger"] = "technical_retry" if retry_all else (
            "first_pass_findings" if first_hits else "none")
        findings = first_hits + second_hits  # A negative recheck never clears earlier evidence.
        categories = {}
        partial = first["status"] == "partial" or second["status"] == "partial"
        for category in ("nudity", "physical_fighting", "graphic_injury_or_weapon_attack"):
            categories[category] = {
                "status": ("partial" if partial else "complete")
                          if category in enabled_categories else "disabled",
                "scope": "sampled_still_frames",
                "finding_count": sum(h["category"] == category for h in findings),
                "validated_on_library": False,
            }
        missing = [cat for cat in categories if cat not in enabled_categories]
        categories["contextual_abuse"] = {
            "status": "human_review_required", "scope": "not_automatically_resolved",
            "finding_count": None, "validated_on_library": False,
        }
        missing.append("contextual_abuse")
        technical_partial = partial or bool(missing[:-1]) or not self.detectors
        return {
            "status": "partial" if technical_partial else "complete",
            "review_status": "ORANGE_REVIEW" if findings or technical_partial
                             else "UNVERIFIED_NO_FLAG",
            "human_review_required": True,
            "categories": categories, "missing_capabilities": missing,
            "findings": findings, "first_pass": first, "second_pass": second,
            "duration_seconds": duration,
            "coverage_note": "Sampled frames only; context and intervening frames remain unverified.",
            "frames_saved": False,
        }
