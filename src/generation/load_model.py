from transformers import AutoTokenizer, AutoModelForCausalLM


class QwenGenerator:
    def __init__(self, model_name: str = "Qwen/Qwen3-0.6B"):

        self.model_name = model_name
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            torch_dtype="auto", device_map="auto")

    def generate_response(self, prompt: str) -> str:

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

        model_inputs = self.tokenizer([text],
                                      return_tensors="pt"
                                      ).to(self.model.device)

        generated_ids = self.model.generate(
            **model_inputs, max_new_tokens=600).tolist()[0]
        output_ids = generated_ids[model_inputs.input_ids.shape[1]:]
        content = self.tokenizer.decode(output_ids, skip_special_tokens=True)
        return content
