llama-server \
  -m models/gguf/FluentlyQwen3-Coder-4B.Q5_K_M.gguf \
  -ngl 99 \
  -c 14336 \
  -np 1 \
  -fa on \
  -ctk q8_0 \
  -ctv q8_0 \
  --host 0.0.0.0 \
  --port 8090
