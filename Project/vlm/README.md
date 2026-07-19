# Remote Qwen + local MuJoCo

The remote process owns the Qwen weights and GPU. The local process renders
MuJoCo, sends one PNG plus the instruction and perceived object IDs, validates
the returned ESA again, and executes it locally.

## Google Colab에서 실제 Qwen 실행

[`notebooks/qwen_remote_colab.ipynb`](../notebooks/qwen_remote_colab.ipynb)를 Google
Colab에 업로드하고 T4 GPU 런타임에서 위에서 아래로 실행한다. 서버 소스가 노트북에
내장되어 있어 별도 ZIP 업로드는 필요 없다. 실제 모델 로딩과 공개 health 검사가
성공하면 노트북이 endpoint와 무작위 API key를 출력한다. 이 두 값을 로컬 MuJoCo
PC에 복사한다. Colab 세션이 종료되면 주소도 종료된다.

## 1. Remote GPU machine

Use a private VM, Colab, or Kaggle session with an NVIDIA GPU. Install the CUDA
PyTorch wheel appropriate for that runtime first, then:

```bash
cd Project
python -m pip install -r requirements-qwen-server.txt
export QWEN_ESA_API_KEY='replace-with-a-long-random-secret'
python scripts/serve_qwen_esa.py --host 0.0.0.0 --port 8000
```

The model loads once at server startup. Default loading is Qwen2.5-VL-3B with
NF4 4-bit quantization. `GET /health` reports whether the process is ready.

Do not expose the plain HTTP port directly to the public internet. Put it behind
an authenticated HTTPS tunnel/reverse proxy and keep `QWEN_ESA_API_KEY` set.

## 2. Local MuJoCo machine

```powershell
cd Project
$env:QWEN_ESA_API_KEY = 'the-same-secret'

.\.venv-mujoco\Scripts\python.exe scripts\run_mujoco_vlm_executor.py `
  --vlm-endpoint https://YOUR-TUNNEL-URL `
  --scenario press_button `
  --instruction "패널의 초록색 버튼을 눌러라" `
  --execute
```

The endpoint may be either the base URL or the complete
`/v1/esa/generate` URL. Local requests time out after 180 seconds by default;
change this with `--vlm-timeout` for slower GPUs.

## Protocol

Request (`POST /v1/esa/generate`):

```json
{
  "protocol_version": "1.0",
  "image_png_base64": "...",
  "instruction": "패널의 초록색 버튼을 눌러라",
  "object_ids": ["red_block", "button_panel", "green_button"]
}
```

The response contains `valid`, `errors`, the raw Qwen text, and a typed ESA.
The local client does not trust the remote result blindly: it reruns Pydantic,
logical validation, and target/effect candidate checks before dispatch.
