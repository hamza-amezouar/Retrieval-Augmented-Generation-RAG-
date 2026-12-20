install:
	@uv sync
# run:
# 	@uv run python3 src

index:
	@echo "uv run python3 -m src index "data/raw/vllm-0.10.1" -max_chunk_size=2000"

search:
	@echo "uv run python3 -m src index "data/raw/vllm-0.10.1" -max_chunk_size=2000"
debug:
	@uv run python3 -m pdb pac-man.py
clean:
	@find . -type d -name "__pycache__" -exec rm -rf {} +
	@find . -type d \( -name ".mypy_cache" -o -name ".pytest_cache" \) -exec rm -rf {} +  
lint:
	@uv run flake8 src/retrieval
	@uv run mypy src/retrieval --warn-return-any \
			--warn-unused-ignores \
			--ignore-missing-imports \
			--disallow-untyped-defs \
			--check-untyped-defs \