# ESP32-S3 AI Backend

Một backend đa chức năng được thiết kế để hoạt động cùng với phần cứng ESP32-S3, hỗ trợ tích hợp trí tuệ nhân tạo (LLMs), xử lý âm thanh (TTS/STT), và liên kết với Home Assistant thông qua giao thức Wyoming.

## 🚀 Tính năng nổi bật
- **FastAPI Server**: Cung cấp các API RESTful tốc độ cao để quản lý Chat, Audio, Web UI.
- **Tích hợp LLM local**: Dùng [`llm.asm`](../) Phase 1 `asm-llm`, model Qwen3 `.asmbin`, **không cloud / không `AsyncOpenAI` cho LLM**. Host-side agent wrapper tự render + validate JSON tool calls; output `/api/v1/openai` vẫn **tương thích format** OpenAI, không phải gọi OpenAI.
- **Xử lý âm thanh full-local Wyoming**: `wyoming-whisper` STT + `wyoming-piper` TTS + `openWakeWord`; Pydub + FFmpeg convert audio. `esp32-backend` **Conversation-only**, không Groq, không Edge-TTS, không cloud TTS. Output `audio_service` / web là **WAV**, không MP3 Edge.
- **Web TTS output**: `/ws/chat`, `/submit`, web `/`. Sau `[end]`, server gửi `audio` + `url` + `mime_type=audio/wav` + `format=wav`, hoặc `audio_error`; `/submit` trả `audio_url`. Browser nhúng `<audio controls>`, `HTMLMediaElement.play()`, `NotAllowedError` → native Play; `audio_status`. **Không cần Home Assistant cho audio web;** optional `play_audio_on_ha`, `PUBLIC_BASE_URL`.
- **Tích hợp Home Assistant (HA)**: 
  - Gọi API HA để điều khiển các thiết bị nhà thông minh (Smart Home).
  - **Wyoming Server (Port 10500)**: Tích hợp trực tiếp với tính năng Voice Assistant của Home Assistant.
- **Tìm kiếm trên Internet**: Sử dụng DuckDuckGo Search (ddgs) để cung cấp thông tin liên tục, thời gian thực cho AI.
- **Dockerized**: Triển khai dễ dàng bằng Docker.

## 🛠 Yêu cầu hệ thống
- Python 3.11+
- [FFmpeg](https://ffmpeg.org/download.html) (Bắt buộc cài đặt trên máy hoặc sử dụng Docker để Pydub xử lý âm thanh)
- Docker (Nếu bạn muốn chạy qua container)

## ⚙️ Cài đặt & Khởi chạy (Local)

1. **Clone repository:**
   ```bash
   git clone <repo-url>
   cd esp32-server-PL/backend
   ```

2. **Cài đặt môi trường ảo và các thư viện:**
   ```bash
   python -m venv venv
   # Kích hoạt môi trường ảo:
   # Trên Windows:
   venv\Scripts\activate
   # Trên macOS/Linux:
   source venv/bin/activate  

   pip install -r requirements.txt
   ```

3. **Một file env duy nhất + config:**
   ```bash
   cd esp32-server
   cp .env.example .env       # nếu `.env` đã có, đừng ghi đè secrets
   ```
   Sửa `.env` trong **`esp32-server/`** (không phải `backend/.env`): `HA_URL`, `HA_TOKEN`, `ESP32_IP`, `LLMASM_ROOT`, optional `ASM_*`, `AGENT_*`, `WYOMING_*`. 
   Secrets chỉ nằm `.env`; không commit. `.env.example` không có secret thật. 
   **Legacy** `OPENROUTER_*`, `GROQ_*` trong `.env` cũ được `extra="ignore"`. 
   Docker Compose trỏ `WYOMING_STT_URI=tcp://whisper:10300`, `WYOMING_TTS_URI=tcp://piper:10200`. 
   Default **fast chatbot**: `AGENT_ENABLE_TOOLS=0`, `AGENT_MAX_STEPS=1`, `AGENT_MAX_OBS_CHARS=8000`, `AGENT_MAX_HISTORY_CHARS=1000`, `ASM_MAX_TOKENS=32`, `ASM_CTX=1024`, `ASM_TIMEOUT=120`, `ASM_THREADS=4`. 
   Model volume mặc định Qwen3-0.6B; Qwen3-1.7B customize volumes + `ASM_MODEL`.

4. **Build `asm-llm` + chuẩn bị model local** (từ repo `llm.asm`, không cloud provider):
   ```bash
   make inference FAST_Q8=1
   # Qwen3-0.6B/1.7B `.asmbin`; ví dụ Qwen3-1.7B:
   # scripts/ci_fetch_model.sh 1.7b
   ```
   Export `ASM_LLM`, `ASM_MODEL`, `ASM_THREADS`, `ASM_CTX`, `ASM_MAX_TOKENS`, `ASM_TIMEOUT` như `.env` mẫu. Máy cần x86-64 **AVX2 + FMA + F16C**, `nasm binutils`, `.asmbin`. `make inference` không sửa `esp32-server`. **`.err_model` của `asm-llm` phải được kiểm trước.**

5. **Khởi chạy Server [Docker Compose]:**
   ```bash
   cd esp32-server
   docker compose up -d --build
   ```
   **Một lệnh.** Web `http://localhost:6060`, Wyoming `10500`, STT `10300`, TTS `10200`, wake word `10400`. 
   **Local `asm-llm` + model đã mount read-only; `LLMASM_ROOT` trỏ repo `llm.asm`.** 

### Local AI trong Docker
Image Python mặc định **không chứa `asm-llm`, không chứa `.asmbin`, không auto-build llm.asm**. Khi chạy `esp32-backend`, mount static `asm-llm` + model read-only vào container và set `ASM_LLM`, `ASM_MODEL`, hoặc **chạy server trên host**. Không commit model/keys.

## 🐳 Triển khai bằng Docker

1. **Build image:**
   ```bash
   cd backend
   docker build -t esp32-ai-backend .
   ```

2. **Chạy container:**
   ```bash
   docker run -d \
     --name esp32_backend \
     -p 6000:6000 \
     -p 10500:10500 \
     --env-file .env \
     esp32-ai-backend
   ```

## 📚 API Endpoints chính
- `/api/v1/chat`: Xử lý giao tiếp với LLM.
- `/api/v1/audio`: Các API liên quan đến âm thanh và chuyển đổi Text-to-Speech.
- `/api/v1/openai`: `POST /api/v1/openai/chat/completions`, format request/response tương thích OpenAI; backend inference là **AI local `asm-llm`, không phải OpenAI cloud**.
- `/`: Giao diện Web UI để quản lý hệ thống.

## 🤝 Tích hợp Home Assistant (hoàn toàn Wyoming local)
Thêm Integration **Wyoming Protocol** trỏ tới IP server + port **`10500`**. `esp32-backend` chỉ advertise **Conversation** (`asm-llm-conversation`), **không** advertise ASR/TTS riêng; không Groq/Edge/OpenAI.

Cấu hình pipeline **Settings → Voice assistants**:
- **Speech-to-text:** Wyoming Whisper `whisper:10300` / `localhost:10300`, language `vi`;
- **Conversation agent:** `asm-llm-conversation` (`esp32-backend`, `10500`);
- **Text-to-speech:** Wyoming Piper `piper:10200` / `localhost:10200`, voice `vi_VN-vais1000-medium`, language `vi`;
- **Wake word:** OpenWakeWord `openwakeword:10400` / `localhost:10400`, hoặc ESP32 `micro_wake_word`;
- **ESP32 satellite:** mic/speaker + HA pipeline; không ESP32 nào chạy LLM.

**Docker Compose `esp32-backend` cần mount `asm-llm` + `.asmbin` + `ASM_*`, hoặc chạy server trên host**; image mặc định không tự chứa local model. `whisper` + `piper` Docker Compose đã wire `WYOMING_STT_URI`, `WYOMING_TTS_URI`. `piper` có thể tải `vi_VN-vais1000-medium` lần đầu; không dùng `en_US-lessac-medium` nếu muốn tiếng Việt.
