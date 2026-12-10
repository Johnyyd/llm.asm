llama-server \
  -m models/gguf/Qwen3-4B-Q4_K_M.gguf \
  -ngl 99 \
  -c 8192 \
  -np 1 \
  --host 127.0.0.1 \
  --port 8090
