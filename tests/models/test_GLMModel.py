import unittest
from unittest.mock import patch

import openai

from llmebench import Benchmark
from llmebench.models import GLMModel

from tests.models.test_OpenAIModel import TestAssetsForOpenAIPrompts


class TestAssetsForGLMPrompts(TestAssetsForOpenAIPrompts):
    @classmethod
    def setUpClass(cls):
        # Load the benchmark assets
        benchmark = Benchmark(benchmark_dir="assets")
        all_assets = benchmark.find_assets()

        cls.assets = [
            asset for asset in all_assets if asset["config"]["model"] in [GLMModel]
        ]

    def test_glm_prompts(self):
        "Test if all assets using this model return data in an appropriate format for prompting"

        self.test_openai_prompts()


class TestGLMConfig(unittest.TestCase):
    def test_glm_config(self):
        "Test if model config parameters passed as arguments are used"
        model = GLMModel(
            api_base="llmebench.qcri.org",
            api_key="secret-key",
            model_name="chatglm3-6b",
        )

        self.assertEqual(openai.api_type, "openai")
        self.assertEqual(
            model.client.base_url.raw_path.decode("utf-8"), "llmebench.qcri.org/"
        )
        self.assertEqual(openai.api_key, "secret-key")
        self.assertEqual(model.model_params["model"], "chatglm3-6b")

    @patch.dict(
        "os.environ",
        {
            "GLM_API_URL": "llmebench.qcri.org",
            "GLM_API_KEY": "secret-key",
            "GLM_MODEL": "chatglm3-6b",
        },
    )
    def test_glm_config_env_var(self):
        "Test if model config parameters passed as environment variables are used"
        model = GLMModel()

        self.assertEqual(openai.api_type, "openai")
        self.assertEqual(
            model.client.base_url.raw_path.decode("utf-8"), "llmebench.qcri.org/"
        )
        self.assertEqual(openai.api_key, "secret-key")
        self.assertEqual(model.model_params["model"], "chatglm3-6b")

    @patch.dict(
        "os.environ",
        {
            "GLM_API_URL": "llmebench.qcri.org",
            "GLM_API_KEY": "secret-key",
            "GLM_MODEL": "chatglm3-6b",
        },
    )
    def test_glm_config_priority(self):
        "Test if model config parameters override environment variables"
        model = GLMModel(model_name="chatglm2-6b")

        self.assertEqual(openai.api_type, "openai")
        self.assertEqual(
            model.client.base_url.raw_path.decode("utf-8"), "llmebench.qcri.org/"
        )
        self.assertEqual(openai.api_key, "secret-key")
        self.assertEqual(model.model_params["model"], "chatglm2-6b")

    def test_glm_temperature_handling(self):
        "Test if temperature=0 is handled correctly by adding epsilon"
        model = GLMModel(
            api_base="llmebench.qcri.org",
            api_key="secret-key",
            model_name="chatglm3-6b",
            temperature=0,
        )

        self.assertGreater(model.model_params["temperature"], 0)
        self.assertLess(model.model_params["temperature"], 1e-6)
