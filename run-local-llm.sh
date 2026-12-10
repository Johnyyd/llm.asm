llama-server \
  -m models/gguf/Qwen3-4B-Q4_K_M.gguf \
  -ngl 99 \
  -c 8192 \
  -np 1 \
  --host 0.0.0.0 \
  --port 8090
