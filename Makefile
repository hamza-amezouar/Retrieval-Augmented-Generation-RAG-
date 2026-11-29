install:
	uv sync


clean:
	@find . -type d -name "__pycache__" -exec rm -rf {} +
	@find . -type d \( -name ".mypy_cache" -o -name ".pytest_cache" \) -exec rm -rf {} + 