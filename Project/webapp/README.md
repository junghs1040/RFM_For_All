# MuJoCo browser UI

This local site keeps one MuJoCo scene alive and connects it to the remote Qwen
ESA service. The remote API key stays in the Python process and is never exposed
to browser JavaScript.

## Run

### Colab connection file (recommended)

Run all cells in `notebooks/qwen_remote_colab.ipynb`. After Qwen and the HTTPS
tunnel pass their health checks, Colab downloads `qwen_esa_connection.json`.
Then one local command validates the connection, starts the MuJoCo web server,
and opens the browser:

```powershell
cd Project
powershell -ExecutionPolicy Bypass -File scripts\start_mujoco_from_colab.ps1
```

The launcher selects the newest `qwen_esa_connection*.json` in Downloads. To
use a specific file or remove the credential file after reading it:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\start_mujoco_from_colab.ps1 `
  -ConnectionFile "C:\path\qwen_esa_connection.json" `
  -DeleteConnectionFile
```

Google requires the user to open Colab, select a GPU runtime, and press Run all;
there is no supported local command that can start an authenticated personal
Colab runtime without that user action.

### Manual environment variables

Start `scripts/serve_qwen_esa.py` on the GPU machine and expose it through an
authenticated HTTPS tunnel. Then run this on the MuJoCo machine:

```powershell
cd Project
$env:QWEN_ESA_ENDPOINT = "https://YOUR-QWEN-TUNNEL"
$env:QWEN_ESA_API_KEY = "same-secret-as-the-remote-server"
.\.venv-mujoco\Scripts\python.exe scripts\serve_mujoco_web.py `
  --scenario place_inside_tray `
  --port 8080
```

Open `http://localhost:8080`, select or reset a scene, and enter a command such as
`앞의 파란 블록을 집어`.

The page displays the current MuJoCo frame, processing phase, grounded ESA,
execution backend, and predicate result. During execution, simulator states are
sampled at 20fps and encoded to H.264 MP4. Once the command finishes, the scene
window becomes a video player; playback starts only when the user presses play.
Videos are written under `outputs/mujoco_web/videos/`. Some supported actions may
report `kinematic_or_force_oracle` in the backend field.
