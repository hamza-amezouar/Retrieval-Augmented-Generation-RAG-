*This project has been created as part of the 42 curriculum by hamezoua.*

# RAG Against the Machine

A Retrieval-Augmented Generation system for question answering over technical documentation and source code.

## Description

This project implements an end-to-end **Retrieval-Augmented Generation (RAG)** pipeline in Python. Its objective is to retrieve relevant information from a local collection of documents and use that information to generate context-grounded answers to user questions.

Rather than relying solely on a language model's internal knowledge, the system extracts and segments documents, builds a lexical index using a custom BM25 implementation, ranks relevant passages, and supplies them to a pretrained Qwen language model.

The project is designed around the vLLM 0.10.1 corpus, including its technical documentation and Python source code. It also accepts custom directories containing supported text files.

The main features are:

- Recursive document discovery and character-based chunking.
- Source tracking through file paths and original character offsets.
- BM25 indexing and top-k retrieval implemented in Python.
- Context augmentation and local answer generation with Qwen3-0.6B.
- Batch retrieval and answer generation from JSON datasets.
- Retrieval evaluation using Recall@1, Recall@3, Recall@5, and Recall@10.
- Command-line interface powered by Python Fire.

## Instructions

### Prerequisites

- Python 3.10 or newer (as declared in `pyproject.toml`).
- [uv](https://docs.astral.sh/uv/getting-started/installation/) for dependency and virtual environment management.
- Git and GNU Make.
- Internet access for the initial dependency and pretrained model downloads.
- Sufficient memory and disk space for the document index and Qwen model.

No API key or external vector database is required. Retrieval runs locally, and answer generation uses a locally loaded pretrained model.

### Installation

Clone the repository and install the dependencies:

```bash
git clone https://github.com/hamza-amezouar/Retrieval-Augmented-Generation-RAG-.git
cd Retrieval-Augmented-Generation-RAG-
make install
```

The installation target executes `uv sync`, which prepares the virtual environment and installs the dependencies defined in `pyproject.toml` and `uv.lock`.

### Prepare the data

The corpus and evaluation datasets are not included in the current repository. Obtain the original project data from the 42 project resources and place it in the following structure, preserving the original file paths used by the evaluation datasets:

```text
data/
├── raw/
│   └── vllm-0.10.1/
└── datasets_public/
    └── public/
        ├── UnansweredQuestions/
        │   └── dataset_docs_public.json
        └── AnsweredQuestions/
            └── dataset_docs_public.json
```

The system creates `data/processed/` when indexing and creates the search-results directory during batch retrieval. These contain generated artifacts and do not need to be populated manually.

### Run the pipeline

From the repository root, execute:

```bash
make run
```

This runs indexing, batch retrieval, and retrieval evaluation in sequence. It does not generate LLM answers.

The individual stages can also be executed separately:

| Command | Purpose |
| --- | --- |
| `make index` | Build the BM25 index and source metadata. |
| `make search` | Retrieve the top 10 chunks for the default example query. |
| `make answer` | Retrieve context and generate an answer to the default query. |
| `make search_dataset` | Retrieve sources for every question in the default unanswered dataset. |
| `make evaluate` | Compare retrieval results with the default labeled reference dataset. |
| `make answer_dataset` | Generate answers for previously retrieved dataset results. |
| `make lint` | Run Flake8 and mypy checks. |
| `make clean` | Remove Python and mypy caches and the local `.vscode` directory. |

Before running batch answer generation with the default output path, create its destination directory:

```bash
mkdir -p data/output/search_results_and_answer
make answer_dataset
```

The Qwen tokenizer and model weights are downloaded from Hugging Face automatically when generation is first run, unless they are already cached locally. Indexing must be completed before retrieval or answer generation.

## System architecture

The system separates corpus preparation from query-time processing. This avoids repeating document extraction and BM25 calculations for every question.

```mermaid
flowchart TD
    subgraph Indexing["Offline indexing"]
        A["Local corpus (.py, .md, .txt)"] --> B["Document extraction"]
        B --> C["Document chunking"]
        C --> D["Tokenization and term frequencies"]
        D --> E["BM25 index statistics and term scores"]
        C --> F["minimal_source.json"]
        E --> G["bm25_score.json"]
    end
    subgraph Retrieval["Query-time processing"]
        H["User question"] --> I["Query normalization"]
        I --> J["BM25 score aggregation"]
        G --> J
        J --> K["Ranked top-k chunks"]
        F --> K
        K --> L["Context augmentation"]
        H --> L
        L --> M["Qwen3-0.6B"]
        M --> N["Generated answer"]
    end
    subgraph Evaluation["Batch evaluation"]
        O["Question dataset"] --> I
        K --> P["Retrieval results"]
        P --> Q["Recall@k evaluator"]
        R["Ground-truth source spans"] --> Q
    end
```

### Pipeline components

| Component | Responsibility |
| --- | --- |
| `src/db/` | Recursively discovers and reads supported source files. |
| `src/chunking/` | Splits documents and records their source positions. |
| `src/indexing/` | Tokenizes chunks, computes corpus statistics, and precomputes BM25 term scores. |
| `src/retrieval/` | Normalizes questions, aggregates scores, sorts chunks, and returns the top-k sources. |
| `src/augmentation/` | Combines retrieved content, the question, and answer instructions into a prompt. |
| `src/generation/` | Loads the Qwen tokenizer and causal language model and generates an answer. |
| `src/answers/` | Produces answers for a complete set of retrieval results. |
| `src/evaluation/` | Compares retrieved and reference source spans and reports recall. |
| `src/models.py` | Defines structured source, index, question, and result models. |
| `src/__main__.py` | Exposes and coordinates the pipeline through the CLI. |

The index is persisted as two JSON files:

- `data/processed/minimal_source.json`: chunk content, source path, and start/end offsets.
- `data/processed/bm25_score.json`: precomputed BM25 contributions for each indexed chunk and its terms.

The chunk's position in the source list serves as its identifier in the score file.

## Chunking strategy

Documents are divided into smaller passages so retrieval can identify specific evidence rather than returning entire files. The default maximum chunk size is **2,000 characters**, configurable through the `index` command.

The implementation selects between two strategies based on the file extension:

### Fixed-size chunking — Python files

`.py` files are segmented into consecutive character ranges of at most the configured size. This keeps the chunk size predictable when indexing source code. The final chunk may be shorter.

### Recursive character splitting — Markdown and text files

For `.md` and `.txt` files, the splitter first attempts to preserve paragraph boundaries using the double-newline separator. Oversized segments are recursively divided, falling back to fixed-size character splitting if no separators remain. Adjacent segments are then merged when their combined size fits within the configured limit.

Both strategies maintain the original text order without adding artificial overlap. Each chunk stores:

- `file_path`: path of the original document.
- `content`: text contained in the chunk.
- `first_character_index`: zero-based starting character offset.
- `last_character_index`: zero-based inclusive ending character offset.

These offsets enable source traceability and comparison with the annotated reference spans during evaluation.

This strategy makes chunking simple and reproducible, although fixed boundaries may divide a Python function or separate related information across chunks. The recursive splitter currently prioritizes paragraph boundaries; it is not an AST-based or token-aware splitter.

## Retrieval method

The retrieval engine uses **Best Matching 25 (BM25)**, a lexical ranking algorithm from information retrieval. It ranks chunks using query-term matching, term frequency, inverse document frequency, and document-length normalization.

### Text preprocessing

For both indexed content and user queries, the system:

1. Replaces non-alphanumeric characters with spaces.
2. Splits the text into tokens.
3. Converts tokens to lowercase.
4. Removes common English stop words while retaining single-character tokens.

During indexing, it counts occurrences of each token. During retrieval, it deduplicates the query tokens so repeated query terms do not contribute multiple times.

### BM25 scoring

For a chunk $D$ and query $Q$, the score is calculated as:

$$
\operatorname{score}(D,Q)=
\sum_{t\in Q}
\operatorname{IDF}(t)
\frac{f(t,D)(k_1+1)}
{f(t,D)+k_1\left(1-b+b\frac{|D|}{\operatorname{avgdl}}\right)}
$$

The inverse document frequency is:

$$
\operatorname{IDF}(t)=
\ln\left(1+\frac{N-\operatorname{df}(t)+0.5}
{\operatorname{df}(t)+0.5}\right)
$$

Where:

- $f(t,D)$ is the frequency of term $t$ in the chunk.
- $N$ is the number of indexed chunks.
- $\operatorname{df}(t)$ is the number of chunks containing the term.
- $\operatorname{avgdl}$ is the average number of retained token occurrences per chunk.
- $|D|$ is the document-length value; this implementation uses the number of distinct retained terms for each chunk.
- $k_1 = 1.5$ controls term-frequency saturation.
- $b = 0.75$ controls length normalization.

The implementation uses distinct-term length for individual chunks but total token occurrences for the corpus average. This differs from conventional BM25, which normally uses consistent token-count lengths for both; it is a potential improvement to investigate through evaluation.

### Ranking

BM25 term contributions are calculated during indexing and saved to disk. At query time, the retriever loads these scores and sums the contributions for matching, unique query tokens in each chunk.

Chunks with matching terms are sorted in descending order of their total score. The first `k` are returned as structured sources, including their original file paths and character offsets. If fewer than `k` chunks match the query, fewer results are returned.

This approach avoids embedding generation and makes ranking inspectable. Its principal limitation is lexical dependence: semantically related passages with different vocabulary can be missed.

## Context augmentation and answer generation

The context augmenter combines the retrieved chunks with the user's question and explicit instructions to use the supplied context as the factual basis of the answer. If the context is insufficient, the model is instructed to acknowledge that limitation rather than invent information.

The generation module uses **Qwen/Qwen3-0.6B** through Hugging Face Transformers and PyTorch. It applies the model's chat template, disables thinking mode, and generates up to 600 new tokens. Only newly generated tokens are decoded as the response.

For batch generation, the model is loaded once and reused across questions. The output JSON preserves each question ID, question, retrieved sources, and generated answer.

Grounded prompts help reduce unsupported answers, but they do not guarantee that every generated statement is correct.

## Performance analysis

### Evaluation methodology

Retrieval is evaluated independently of generation using the provided answered and unanswered datasets. The evaluator matches questions by their identifiers and compares every annotated source span with the first `k` retrieved chunks.

A retrieved chunk is considered a match when it has the same file path as the reference source and reaches an interval Intersection over Union (IoU) threshold of **0.05** in the evaluator.

For each question, recall measures the proportion of its annotated sources matched by the retrieved chunks:

$$
\operatorname{Recall@k}(q)=
\frac{\text{number of reference sources matched in top k}}
{\text{total number of reference sources for q}}
$$

The reported score averages these per-question contributions over the number of questions in the reference dataset.

For example, if two of a question's three annotated sources are found among the top five results, that question contributes $2/3$ to Recall@5.

### Recall@k results

The evaluator reports the following metrics. Measured scores have not been included because the current repository does not contain the evaluation dataset or recorded benchmark results.

| Metric | Measured score | Interpretation |
| --- | --- | --- |
| Recall@1 | Not available | Quality of the highest-ranked result. |
| Recall@3 | Not available | Coverage within the first three results. |
| Recall@5 | Not available | Coverage within the first five results; the main validation metric. |
| Recall@10 | Not available | Coverage within the first ten results. |

Run `make run` with the original corpus and labeled public documentation dataset to reproduce the evaluation. The program also checks dataset-specific thresholds using the accumulated Recall@5 contribution: 80 for documentation and 50 for code. For a complete 100-question dataset, these correspond to 80% and 50%, respectively. For other dataset sizes, interpret the normalized recall printed by the evaluator separately from that check.

### Computational performance and trade-offs

- **Indexing:** Corpus preprocessing and BM25 contribution computation are performed ahead of retrieval. The resulting index can be reused across multiple questions.
- **Retrieval:** For $m$ unique query terms and $n$ indexed score entries, the current implementation scans up to $O(mn)$ entries, then sorts the matching chunks. An inverted posting-list index or partial top-k selection could reduce query-time work as the corpus grows.
- **Batch processing:** Batch retrieval loads the two JSON artifacts once rather than reopening them for every question.
- **Generation:** Inference adds latency and memory requirements beyond lexical retrieval. Larger values of `k` supply more context but may increase prompt length, generation cost, and irrelevant information.
- **Memory and storage:** The source content and term scores are stored in JSON. This is easy to inspect and reuse but can be less compact than specialized retrieval indexes on large datasets.

A higher recall indicates that more annotated evidence is retrieved; it does not, on its own, establish answer correctness or generation speed. Reliable numerical performance comparisons require the same corpus, question set, chunk size, BM25 parameters, and hardware.

## Design decisions

| Decision | Rationale and trade-off |
| --- | --- |
| Custom BM25 implementation | Makes the retrieval algorithm transparent and demonstrates its underlying statistics without depending on a ready-made search framework. |
| Character-based segmentation | Provides reproducible offsets against the source files and makes chunking straightforward to evaluate. |
| File-specific chunking strategies | Balances predictable segmentation for source code with preservation of paragraph boundaries for documentation. |
| Persistent JSON artifacts | Separates indexing from retrieval, permits inspection of intermediate data, and avoids recomputing BM25 statistics for every query. |
| Modular pipeline | Keeps ingestion, chunking, indexing, retrieval, augmentation, generation, and evaluation independently understandable and maintainable. |
| Pydantic data models | Define and validate the structure of source metadata, datasets, and retrieval results. |
| Local Qwen3-0.6B model | Provides a comparatively small pretrained generator without requiring a hosted inference API key. |
| Python Fire and uv | Expose configurable CLI commands and standardize dependency installation. |

## Challenges faced

| Challenge | Approach and remaining limitation |
| --- | --- |
| Preserving references after splitting documents | Store original paths and character offsets with every chunk. This enables traceability and span-based evaluation. |
| Retrieving useful passages from noisy technical text | Normalize tokens, filter common stop words, and use BM25 weighting to prioritize informative matches. Exact lexical search can still miss synonyms or split identifiers. |
| Balancing chunk size and retrieval quality | Apply file-dependent segmentation with a configurable size limit. Further benchmarking is needed to find the best size for each corpus. |
| Avoiding repeated indexing work | Precompute and persist BM25 contributions, allowing the same corpus index to be reused for later queries. |
| Providing grounded generated answers | Build an explicit context-first prompt with an instruction to acknowledge insufficient information. Model output still requires verification. |
| Evaluating non-identical source boundaries | Match by source path and interval IoU instead of requiring exactly identical offsets. The evaluator should be tested further on single-character spans and non-overlapping intervals. |

## Example usage

All commands should be executed from the repository root after installation.

### 1. Index the vLLM corpus

```bash
uv run python3 -m src index \
  --max_chunk_size=2000 \
  --data_directory=data/raw/vllm-0.10.1
```

This generates the two JSON index artifacts under `data/processed/`.

### 2. Search for relevant passages

```bash
uv run python3 -m src search \
  --query="What activation formats does the fused batched MoE layer return in vLLM?" \
  --k=10
```

The CLI prints the paths of the retrieved files and the associated character ranges, using the format `file_path[start,end]`.

### 3. Generate a context-grounded answer

```bash
uv run python3 -m src answer \
  --query="What activation formats does the fused batched MoE layer return in vLLM?" \
  --k=10
```

The system retrieves relevant chunks, constructs an augmented prompt, and prints the response generated by Qwen.

### 4. Run batch retrieval and evaluate it

```bash
uv run python3 -m src search_dataset \
  --dataset_path=data/datasets_public/public/UnansweredQuestions/dataset_docs_public.json \
  --save_directory=data/output/search_results \
  --k=10

uv run python3 -m src evaluate \
  --student_search_results_path=data/output/search_results/dataset_docs_public.json \
  --dataset_path=data/datasets_public/public/AnsweredQuestions/dataset_docs_public.json
```

The retrieval output contains structured results for every question, and the evaluator prints Recall@1, Recall@3, Recall@5, and Recall@10.

### 5. Generate answers for the retrieved questions

```bash
mkdir -p data/output/search_results_and_answer

uv run python3 -m src answer_dataset \
  --student_search_results_path=data/output/search_results/dataset_docs_public.json \
  --save_directory=data/output/search_results_and_answer
```

The generated answers are saved together with their question IDs and retrieved sources.

### 6. Try a custom corpus

If the original 42 corpus is not available, create a small standalone example:

```bash
mkdir -p data/raw/demo
printf '%s\n' 'BM25 ranks documents using query terms and document statistics.' \
  > data/raw/demo/retrieval.txt

uv run python3 -m src index --data_directory=data/raw/demo
uv run python3 -m src search --query="How does BM25 rank documents?" --k=1
```

This demonstrates custom document indexing and retrieval without the evaluation datasets or generation model. **Note:** indexing replaces the existing processed artifacts. Re-index the original corpus before running the project evaluation.

## Resources

### Foundational references

- Lewis et al., [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401) (2020) — the foundational RAG research paper.
- Robertson and Zaragoza, [The Probabilistic Relevance Framework: BM25 and Beyond](https://www.staff.city.ac.uk/~sbrp622/papers/foundations_bm25_review.pdf) (2009) — theoretical background for BM25 and probabilistic retrieval.
- [Introduction to Information Retrieval](https://nlp.stanford.edu/IR-book/) — background on indexing, ranking, and evaluation.

### Documentation

- [Python documentation](https://docs.python.org/3/) — standard library, typing, and file processing.
- [Python Fire guide](https://google.github.io/python-fire/guide/) — command-line interface.
- [Pydantic documentation](https://docs.pydantic.dev/latest/) — structured data models and validation.
- [uv documentation](https://docs.astral.sh/uv/) — dependency and environment management.
- [Hugging Face Transformers documentation](https://huggingface.co/docs/transformers/index) — model loading, tokenization, and generation.
- [Qwen3-0.6B model card](https://huggingface.co/Qwen/Qwen3-0.6B) — the language model used for answer generation.
- [vLLM documentation](https://docs.vllm.ai/en/v0.10.1/) — reference documentation for the target corpus.

### AI usage

ChatGPT was used as a documentation assistant to help formulate concise Python docstrings for the recursive character text splitter, review the repository's architecture and implementation details, and draft this README. Assistance was also sought for non-behavior-changing Python linting and formatting guidance.

The Qwen3-0.6B model is used directly within the application for the generation stage (`src/generation/load_model.py`), receiving the context-enriched prompt produced by `src/augmentation/context_augmenter.py`. The retrieval, chunking, indexing, and evaluation logic runs as Python code rather than being delegated to the language model.

