import modal

app = modal.App("frevia-id-verification")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install(
        "libglib2.0-0",
        "libgl1",
        "libegl1",
        "libgles2",
        "libgomp1",
        "ffmpeg",
        "libsm6",
        "libxext6",
    )
    .pip_install("torch", index_url="https://download.pytorch.org/whl/cpu")
    .pip_install(
        "fastapi==0.128.0",
        "uvicorn[standard]==0.40.0",
        "python-multipart==0.0.12",
        "numpy==2.3.5",
        "opencv-python-headless==4.10.0.84",
        "pillow==12.3.0",
        "onnxruntime==1.24.3",
        "rapidocr-onnxruntime==1.4.4",
        "mediapipe==1.0.1",
    )
    .add_local_dir("app", remote_path="/app/app", ignore=["**/__pycache__", "**/*.pyc"])
    .add_local_dir("models", remote_path="/app/models", ignore=["**/__pycache__", "**/*.pyc"])
)


@app.function(
    image=image,
    cpu=2.0,
    memory=4096,
    timeout=120,
    scaledown_window=300,
    min_containers=0,
)
@modal.concurrent(max_inputs=10)
@modal.asgi_app()
def web():
    import os
    import sys

    os.chdir("/app")
    if "/app" not in sys.path:
        sys.path.insert(0, "/app")
    from app.main import app as fastapi_app

    return fastapi_app
