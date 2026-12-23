from typing import Any

from transformers import AutoTokenizer, AutoModelForCausalLM


class QwenGenerator:

    """Generate natural language responses using a pretrained Qwen model.

    Provides functionality for loading a Qwen causal language model
    and its tokenizer, formatting input prompts using the model's
    chat template, and generating responses through autoregressive
    text generation.
    """

    def __init__(self, model_name: str = "Qwen/Qwen3-0.6B"):

        """Initialize the Qwen language model and tokenizer.

        Loads the specified pretrained model and its corresponding tokenizer
        for subsequent text generation.

        Args:
            model_name: The Hugging Face model identifier used to load
                the pretrained model and tokenizer.
        """

        self.model_name: str = model_name
        self.tokenizer: Any = AutoTokenizer.from_pretrained(self.model_name)
        self.model: Any = AutoModelForCausalLM.from_pretrained(self.model_name)

    def generate_response(self, prompt: str) -> str:

        """Generate a text response from the provided prompt.

        Formats the input prompt using the model's chat template,
        tokenizes the formatted input, generates new tokens using
        the loaded causal language model, and decodes the generated
        tokens into a text response.

        Args:
            prompt: The input prompt containing the instructions,
                context, and user query.

        Returns:
            The generated text response.

        Raises:
            TypeError: If the provided prompt is not a string.
        """

        if not isinstance(prompt, str):
            raise TypeError(
                f"prompt most be str but you're given {type(prompt)}")

        message = [
            {"role": "user", "content": prompt}
            ]
        text = self.tokenizer.apply_chat_template(
            message,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False)

        model_inputs = self.tokenizer([text], return_tensors="pt"
                                      ).to(self.model.device)['input_ids']

        generated_ids = self.model.generate(model_inputs, max_new_tokens=600)

        net_generated_ids = generated_ids[0][len(model_inputs[0]):]

        return str((self.tokenizer.decode(
            net_generated_ids, skip_special_tokens=True)))
