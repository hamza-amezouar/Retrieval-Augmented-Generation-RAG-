from src.chunking.chunker import MinimalObjectCreator
import fire

minimal_objects = MinimalObjectCreator()
chunks_objects = minimal_objects.Create_chunks_and_get_minimal_objects("data/raw/vllm-0.10.1")

if __name__ == "__main__":
    fire.Fire(minimal_objects)