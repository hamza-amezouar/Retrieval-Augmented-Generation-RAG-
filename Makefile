defualt_query = "What activation formats does the fused batched MoE layer return in vLLM?"
install:
	@uv sync
run:
	@uv run python3 -m src index
	@uv run python3 -m src search_dataset
	@uv run python3 -m src evaluate
	

index:
	@uv run python3 -m src index

search:
	@uv run python3 -m src search $(defualt_query) -k 10

answer:
	@uv run python3 -m src answer -query $(defualt_query) -k 10

search_dataset:
	@uv run python3 -m src search_dataset

answer_dataset:
	@uv run python3 -m src answer_dataset

evaluate:
	@uv run python3 -m src evaluate
debug:
	@uv run python3 -m pdb src
clean:
	@find . -type d -name "__pycache__" -exec rm -rf {} +
	@find . -type d \( -name ".mypy_cache" -o -name ".vscode" \) -exec rm -rf {} +  
lint:
	@uv run flake8 src
	@uv run mypy src --warn-return-any \
			--warn-unused-ignores \
			--ignore-missing-imports \
			--disallow-untyped-defs \
			--check-untyped-defs \