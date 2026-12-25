@echo off
echo ========================================
echo Kaki 2.0 Setup
echo ========================================
echo.

REM Create virtual environment
echo [1/4] Creating virtual environment...
python -m venv venv
call venv\Scripts\activate

REM Upgrade pip
echo [2/4] Upgrading pip...
python -m pip install --upgrade pip

REM Install requirements
echo [3/4] Installing requirements...
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu124
pip install "transformers>=4.52.1" accelerate datasets scipy soundfile openai tqdm pyyaml

REM Login to HuggingFace (for gated CSM-1B / Llama-3.2-1B weights)
echo [4/4] Setup complete!
echo.
echo Next steps:
echo 1. Login to HuggingFace: huggingface-cli login
echo    - Accept terms and get access to sesame/csm-1b
echo    - If using Llama-3.2-1B weights, also get access to meta-llama/Llama-3.2-1B
echo.
echo 2. Run test: python test_pipeline.py
echo.
echo NOTE: CSM-1B and Qwen will be downloaded on first run
echo.

pause
