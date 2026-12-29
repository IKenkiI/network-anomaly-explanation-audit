FROM python:3.12.3-slim

ENV PYTHONUNBUFFERED=1 \
    OPENBLAS_NUM_THREADS=1 \
    OMP_NUM_THREADS=1 \
    MPLCONFIGDIR=/tmp/matplotlib

WORKDIR /app
COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt
COPY input_manifest.json download_inputs.py ./
COPY data_prep.py evaluation.py insertion_audit.py run_all.py visuals.py ranking_audit.py transfer_stats.py ./
ENTRYPOINT ["python", "-B", "run_all.py"]
