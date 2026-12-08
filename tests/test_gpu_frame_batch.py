"""Regression checks for useful GPU batching and bounded CPU decode overlap."""
import sys
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from content_checker.visual import VisualAnalyzer, TransformersQwenViolenceAdapter


class Frame:
    shape = (1, 1, 3)
    dtype = 'uint8'
    size = 3
    def __init__(self, value): self.value = value
    def tobytes(self): return bytes([self.value]) * 3


class Detector:
    name = 'fake_gpu'
    categories = ('nudity',)
    def __init__(self, fail_batch=False, bad_frame=None, ready=None):
        self.batch_calls = []
        self.single_calls = []
        self.fail_batch = fail_batch
        self.bad_frame = bad_frame
        self.ready = ready
    def hits(self, frame):
        if frame.value == self.bad_frame: raise RuntimeError('single failed')
        return [{'category': 'nudity', 'label': str(frame.value)}]
    def predict(self, frame):
        self.single_calls.append(frame.value)
        return self.hits(frame)
    def predict_many(self, frames):
        self.batch_calls.append([f.value for f in frames])
        if self.ready is not None and not self.ready.wait(3):
            raise RuntimeError('CPU failed to prefetch while inference was active')
        if self.fail_batch: raise RuntimeError('simulated CUDA OOM')
        return [self.hits(f) for f in frames]


class FrameBatchTests(unittest.TestCase):
    def run_pass(self, values, detector, batch=2, cache=True, bad_decode=None, ready=None, analyzer=None):
        class Capture:
            def __init__(self, *_): self.t=0
            def isOpened(self): return True
            def set(self, prop, value): self.t=value; return True
            def get(self, prop): return 25 if prop==1 else self.t
            def read(self):
                i=int(self.t/1000)
                if ready is not None and i>=2: ready.set()
                if i==bad_decode: return False,None
                return True,Frame(values[i])
            def release(self): pass
        analyzer = analyzer or object.__new__(VisualAnalyzer)
        analyzer.cfg={'cache_identical_frames':cache, 'inference_batch_frames':batch}
        analyzer.detectors=[detector]
        cv=SimpleNamespace(VideoCapture=Capture,CAP_PROP_FPS=1,CAP_PROP_POS_MSEC=2)
        with patch.dict(sys.modules, {'cv2':cv}):
            return analyzer._run_pass('clip',list(range(len(values))),1,len(values),len(values))

    def test_two_frames_batch_and_prefetch(self):
        ready=threading.Event()
        detector=Detector(ready=ready)
        hits, report=self.run_pass([1,2,3,4],detector,ready=ready)
        self.assertEqual(detector.batch_calls,[[1,2],[3,4]])
        self.assertEqual(detector.single_calls,[])
        self.assertEqual(report['inference_calls'],4)
        self.assertEqual(report['model_invocations'],2)
        self.assertEqual(report['batch_fallbacks'],0)
        self.assertEqual(report['status'],'complete')
        self.assertEqual([h['timestamp_s'] for h in hits],[0,1,2,3])

    def test_oom_batch_retries_all_frames_without_coverage_loss(self):
        detector=Detector(fail_batch=True)
        hits,report=self.run_pass([1,2,3,4],detector)
        self.assertEqual(detector.batch_calls,[[1,2]])
        self.assertEqual(detector.single_calls,[1,2,3,4])
        self.assertEqual(report['batch_fallbacks'],1)
        self.assertEqual(report['status'],'complete')
        self.assertEqual([h['label'] for h in hits],['1','2','3','4'])

    def test_cuda_oom_avoids_repeating_failed_batch_on_next_video(self):
        detector=Detector(fail_batch=True)
        analyzer=object.__new__(VisualAnalyzer)
        first, report1=self.run_pass([1,2],detector,analyzer=analyzer)
        second, report2=self.run_pass([3,4],detector,analyzer=analyzer)
        self.assertEqual(detector.batch_calls,[[1,2]])
        self.assertEqual(detector.single_calls,[1,2,3,4])
        self.assertEqual([x['label'] for x in first+second],['1','2','3','4'])
        self.assertEqual(report1['status'],report2['status'])
        self.assertEqual(report2['status'],'complete')

    def test_four_frame_oom_downshifts_to_two_when_two_fit(self):
        class TwoFit(Detector):
            def predict_many(self, frames):
                if len(frames)>2:
                    self.batch_calls.append([f.value for f in frames])
                    raise RuntimeError('CUDA out of memory')
                return super().predict_many(frames)
        detector=TwoFit()
        analyzer=object.__new__(VisualAnalyzer)
        a,_=self.run_pass([1,2,3,4],detector,batch=4,analyzer=analyzer)
        b,report=self.run_pass([5,6,7,8],detector,batch=4,analyzer=analyzer)
        self.assertEqual(detector.batch_calls,[[1,2,3,4],[1,2],[3,4],[5,6],[7,8]])
        self.assertEqual(detector.single_calls,[])
        self.assertEqual([h['label'] for h in a+b],list('12345678'))
        self.assertEqual(report['status'],'complete')

    def test_partial_when_single_inference_fails(self):
        detector=Detector(fail_batch=True,bad_frame=2)
        hits,report=self.run_pass([1,2,3,4],detector)
        self.assertEqual(report['status'],'partial')
        self.assertEqual(report['detector_errors']['fake_gpu'],1)
        self.assertEqual([h['timestamp_s'] for h in hits],[0,2,3])

    def test_identical_frames_retain_every_timestamp(self):
        detector=Detector()
        hits,report=self.run_pass([1,1,2,1,3,3],detector)
        self.assertEqual(report['prediction_cache_hits'],3)
        self.assertEqual(report['inference_calls'],3)
        self.assertEqual([h['label'] for h in hits],['1','1','2','1','3','3'])
        self.assertEqual([h['timestamp_s'] for h in hits],list(range(6)))

    def test_failed_decode_remains_partial(self):
        hits,report=self.run_pass([1,2,3,4],Detector(),bad_decode=1)
        self.assertEqual(report['status'],'partial')
        self.assertEqual(report['decoded_count'],3)
        self.assertEqual([h['timestamp_s'] for h in hits],[0,2,3])

    def test_batch_adapter_maps_answers_to_correct_frame(self):
        import numpy as np
        from contextlib import nullcontext
        class TokenRows:
            shape=(4, 5)
            def __getitem__(self, item): return self
        class Inputs(dict):
            def to(self, device): return self
        class Processor:
            def apply_chat_template(self, messages, **kwargs):
                return messages[0]['content'][1]['text']
            def __call__(self, **kwargs):
                self.text=kwargs['text'];self.images=kwargs['images']
                return Inputs(input_ids=TokenRows())
            def batch_decode(self, tokens, **kwargs): return ['yes','no','no','yes']
        processor=Processor()
        adapter=object.__new__(TransformersQwenViolenceAdapter)
        adapter.categories=('physical_fighting','graphic_injury_or_weapon_attack')
        adapter.processor=processor
        adapter.device='cuda:0';adapter.max_pixels=100;adapter.max_new_tokens=16
        adapter.model=SimpleNamespace(generate=lambda **kw: TokenRows())
        frames=[np.zeros((4,4,3),dtype=np.uint8),np.full((4,4,3),255,dtype=np.uint8)]
        with patch.dict(sys.modules, {'torch':SimpleNamespace(inference_mode=nullcontext)}):
            result=adapter.predict_many(frames)
        self.assertEqual([row[0]['category'] for row in result],list(adapter.categories))
        self.assertEqual(len(processor.images),4)
        self.assertEqual(processor.images[0].getpixel((0,0)),(0,0,0))
        self.assertEqual(processor.images[2].getpixel((0,0)),(255,255,255))
        self.assertEqual(processor.text[:2],processor.text[2:])


if __name__=='__main__': unittest.main()
