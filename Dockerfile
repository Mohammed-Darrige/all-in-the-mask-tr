FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN useradd --create-home --shell /bin/bash appuser && \
    pip install --no-cache-dir --only-binary :all: --index-url https://download.pytorch.org/whl/cpu torch==2.15.0 && \
    pip install --no-cache-dir --only-binary :all: transformers==5.27.1 scikit-learn==1.10.0 numpy==2.5.5 PyYAML==6.0.5 matplotlib==3.11.2 pytest==9.2.0

COPY --chown=appuser:appuser configs/ configs/
COPY --chown=appuser:appuser src/ src/
COPY --chown=appuser:appuser scripts/ scripts/
COPY --chown=appuser:appuser tests/ tests/

USER appuser

CMD ["pytest", "-v", "tests/test_pipeline.py"]
