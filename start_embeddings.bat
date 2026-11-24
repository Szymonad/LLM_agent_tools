@echo off
rem Starts only the embedding server, on the CPU, for building the index with start_vlm.bat.
rem A 500-token chunk plus its prefix and PDF name passes the default batch of 512 tokens,
rem so the batch is raised to EmbeddingGemma's 2048-token context.
cd /d "%~dp0"

start "embeddings 8082 - EmbeddingGemma" cmd /k .\models\LIama\llama-server.exe -m .\models\embeddings\embeddinggemma-300M-Q8_0.gguf --embeddings -ngl 0 -c 2048 -b 2048 -ub 2048 --port 8082
