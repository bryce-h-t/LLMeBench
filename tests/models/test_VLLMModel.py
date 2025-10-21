import unittest
from unittest.mock import patch

import openai

from llmebench import Benchmark
from llmebench.models import VLLMModel

from tests.models.test_OpenAIModel import TestAssetsForOpenAIPrompts


class TestAssetsForVLLMPrompts(TestAssetsForOpenAIPrompts):
    @classmethod
    def setUpClass(cls):
        # Load the benchmark assets
        benchmark = Benchmark(benchmark_dir="assets")
        all_assets = benchmark.find_assets()

        cls.assets = [
            asset for asset in all_assets if asset["config"]["model"] in [VLLMModel]
        ]

    def test_vllm_prompts(self):
        "Test if all assets using this model return data in an appropriate format for prompting"

        self.test_openai_prompts()


class TestVLLMConfig(unittest.TestCase):
    def test_vllm_config(self):
        "Test if model config parameters passed as arguments are used"
        model = VLLMModel(
            api_base="llmebench.qcri.org",
            api_key="secret-key",
            model_name="private-model",
        )

        self.assertEqual(openai.api_type, "openai")
        self.assertEqual(
            model.client.base_url.raw_path.decode("utf-8"), "llmebench.qcri.org/"
        )
        self.assertEqual(openai.api_key, "secret-key")
        self.assertEqual(model.model_params["model"], "private-model")

    @patch.dict(
        "os.environ",
        {
            "VLLM_API_URL": "llmebench.qcri.org",
            "VLLM_API_KEY": "secret-key",
            "VLLM_MODEL": "private-model",
        },
    )
    def test_vllm_config_env_var(self):
        "Test if model config parameters passed as environment variables are used"
        model = VLLMModel()

        self.assertEqual(openai.api_type, "openai")
        self.assertEqual(
            model.client.base_url.raw_path.decode("utf-8"), "llmebench.qcri.org/"
        )
        self.assertEqual(openai.api_key, "secret-key")
        self.assertEqual(model.model_params["model"], "private-model")

    @patch.dict(
        "os.environ",
        {
            "VLLM_API_URL": "llmebench.qcri.org",
            "VLLM_API_KEY": "secret-key",
            "VLLM_MODEL": "private-model",
        },
    )
    def test_vllm_config_priority(self):
        "Test if model config parameters override environment variables"
        model = VLLMModel(model_name="another-model")

        self.assertEqual(openai.api_type, "openai")
        self.assertEqual(
            model.client.base_url.raw_path.decode("utf-8"), "llmebench.qcri.org/"
        )
        self.assertEqual(openai.api_key, "secret-key")
        self.assertEqual(model.model_params["model"], "another-model")

    def test_temperature_tolerance(self):
        "Test if temperature tolerance adjustment works correctly"
        model_zero_temp = VLLMModel(
            api_base="llmebench.qcri.org",
            api_key="secret-key",
            model_name="private-model",
            temperature=0,
        )
        self.assertEqual(model_zero_temp.temperature, 1e-7)

        model_normal_temp = VLLMModel(
            api_base="llmebench.qcri.org",
            api_key="secret-key",
            model_name="private-model",
            temperature=0.5,
        )
        self.assertEqual(model_normal_temp.temperature, 0.5)
