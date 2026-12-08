"""Lightweight batching contract tests; no models or CUDA installed locally."""
import contextlib
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from content_checker.visual import TransformersQwenViolenceAdapter, VIOLENCE_PROMPTS


class CategoryBatchTests(unittest.TestCase):
    def run_batch(self, answers):
        adapter = object.__new__(TransformersQwenViolenceAdapter)
        adapter.categories = tuple(VIOLENCE_PROMPTS)
        adapter.device = 'cuda:0'
        adapter.max_pixels = 401408
        adapter.max_new_tokens = 16
        adapter.processor = MagicMock()
        adapter.processor.apply_chat_template.side_effect = ['prompt1', 'prompt2']
        inputs = MagicMock()
        inputs.__getitem__.return_value.shape = (2, 50)
        adapter.processor.return_value.to.return_value = inputs
        adapter.processor.batch_decode.return_value = answers
        adapter.model = MagicMock()
        image = SimpleNamespace(width=320, height=240)
        modules = {
            'cv2': SimpleNamespace(cvtColor=lambda a, b: a, COLOR_BGR2RGB=1),
            'torch': SimpleNamespace(inference_mode=contextlib.nullcontext),
            'PIL': SimpleNamespace(Image=SimpleNamespace(fromarray=lambda a: image)),
        }
        with patch.dict(sys.modules, modules):
            output = adapter.predict(object())
        self.assertEqual(adapter.model.generate.call_count, 1)
        self.assertEqual(adapter.processor.call_args.kwargs['text'], ['prompt1', 'prompt2'])
        self.assertEqual(len(adapter.processor.call_args.kwargs['images']), 2)
        adapter.model.generate.return_value.__getitem__.assert_called_once_with(
            (slice(None), slice(50, None)))
        return output

    def test_categories_keep_independent_answers(self):
        result = self.run_batch(['no', 'yes'])
        self.assertEqual([x['category'] for x in result], [tuple(VIOLENCE_PROMPTS)[1]])

    def test_missing_answer_fails_closed(self):
        with self.assertRaisesRegex(RuntimeError, 'incomplete frame/category batch'):
            self.run_batch(['no'])

    def test_unclear_answer_is_not_silently_safe(self):
        with self.assertRaises(ValueError):
            self.run_batch(['uncertain', 'no'])


if __name__ == '__main__':
    unittest.main()
