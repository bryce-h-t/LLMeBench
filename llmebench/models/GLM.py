import os

from llmebench.models.OpenAI import OpenAIModel


class GLMModel(OpenAIModel):
    """
    GLM Model interface. Can be used for models hosted using ChatGLM
    https://github.com/THUDM/ChatGLM3

    Accepts all arguments used by `OpenAIModel`, and overrides the arguments listed
    below with GLM-specific variables.

    See the [https://github.com/THUDM/ChatGLM3/tree/main/openai_api_demo](openai_api_demo)
    page in ChatGLM's documentation for supported models and instructions on setting up
    the OpenAI-compatible API server.

    Arguments
    ---------
    api_base : str
        URL where the model is hosted. If not provided, the implementation will look at
        environment variable `GLM_API_URL`
    api_key : str
        Authentication token for the API. If not provided, the implementation will derive it
        from environment variable `GLM_API_KEY`
    model_name : str
        Name of the model to use. If not provided, the implementation will derive it from
        environment variable `GLM_MODEL`
    temperature : float
        Temperature value to use for the model. Defaults to zero for reproducibility.
        Note: GLM may have issues with temperature=0, so a small epsilon (1e-7) is added
        if temperature is exactly 0.
    top_p : float
        Top P value to use for the model. Defaults to 0.95
    max_tokens : int
        Maximum number of tokens to pass to the model. Defaults to 1512
    """

    def __init__(
        self,
        api_base=None,
        api_key=None,
        model_name=None,
        temperature=0,
        top_p=0.95,
        max_tokens=1512,
        **kwargs,
    ):
        # API parameters
        api_base = api_base or os.getenv("GLM_API_URL")
        api_key = api_key or os.getenv("GLM_API_KEY")
        model_name = model_name or os.getenv("GLM_MODEL")

        if api_base is None:
            raise Exception(
                "API url must be provided as model config or environment variable (`GLM_API_URL`)"
            )
        if api_key is None:
            raise Exception(
                "API key must be provided as model config or environment variable (`GLM_API_KEY`)"
            )
        if model_name is None:
            raise Exception(
                "Model name must be provided as model config or environment variable (`GLM_MODEL`)"
            )

        tolerance = 1e-7
        if temperature < tolerance:
            temperature += tolerance

        super(GLMModel, self).__init__(
            api_base=api_base,
            api_key=api_key,
            model_name=model_name,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            **kwargs,
        )
