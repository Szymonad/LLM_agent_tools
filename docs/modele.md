# Modele

Pliki w `models/`. Źródło każdego pliku sprawdzone 2026-11-27: rozmiar lokalnego pliku zgadza się co do bajta z plikiem w repozytorium na Hugging Face.
Silnik: llama.cpp b10842, https://github.com/ggml-org/llama.cpp/releases/tag/b10842 (`models/LIama/`).

## Używane

| Rola | Plik | Rozmiar | Port | Gdzie liczy | Pobrany z | Model bazowy |
|---|---|---|---|---|---|---|
| chat, router, sędzia, streszczenia PDF-ów | `llm/Qwen_Qwen3-8B-IQ4_XS.gguf` | 4,56 GB | 8081 | GPU | https://huggingface.co/bartowski/Qwen_Qwen3-8B-GGUF | https://huggingface.co/Qwen/Qwen3-8B |
| embeddingi fragmentów i pytań | `embeddings/embeddinggemma-300M-Q8_0.gguf` | 334 MB | 8082 | CPU | https://huggingface.co/ggml-org/embeddinggemma-300M-GGUF | https://huggingface.co/google/embeddinggemma-300m |
| opisy obrazków przy budowie indeksu | `vlm/Qwen3VL-4B-Instruct-Q4_K_M.gguf` + `vlm/mmproj-Qwen3VL-4B-Instruct-Q8_0.gguf` | 2,50 GB + 454 MB | 8083 | GPU (zamiast chatu) | https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct-GGUF | https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct |
| reranker (test, jeszcze nie w agencie) | `reranker/qwen3-reranker-0.6b-q8_0.gguf` | 639 MB | 8084 | CPU | https://huggingface.co/ggml-org/Qwen3-Reranker-0.6B-Q8_0-GGUF | https://huggingface.co/Qwen/Qwen3-Reranker-0.6B |

Reranker: SHA256 `22c9979ce4fbcdc5acdc310c6641c32797eff1aa980b8f7a2db8a8ea23429a48` (zgodny z HF). Wybrany z `ggml-org`, bo część społecznościowych konwersji GGUF tego modelu daje w `/v1/rerank` wyniki bliskie zera.

## Pobrane, nieużywane w agencie PDF

| Plik | Rozmiar | Pobrany z | Model bazowy |
|---|---|---|---|
| `llm/Meta-Llama-3.1-8B-Instruct-IQ4_XS.gguf` | 4,45 GB | https://huggingface.co/bartowski/Meta-Llama-3.1-8B-Instruct-GGUF | https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct |
| `llm/Llama-PLLuM-8B-instruct.IQ4_XS.gguf` | 4,48 GB | https://huggingface.co/mradermacher/Llama-PLLuM-8B-instruct-GGUF (nie wersja `-2512`, ta ma inny rozmiar) | https://huggingface.co/CYFRAGOVPL/Llama-PLLuM-8B-instruct |

## Rozważane, niepobrane

| Model | Link | Dlaczego |
|---|---|---|
| Qwen3-Embedding-0.6B | https://huggingface.co/Qwen/Qwen3-Embedding-0.6B | ok. +2 pkt MMTEB retrieval vs EmbeddingGemma (`wnioski_eval.md`, kierunek 10) |
