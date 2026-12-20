# Base environment
FROM python:3.14.5-slim-trixie AS base

WORKDIR /app

# Install curl for lightweight container health checks
RUN apt-get update && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

# Prevent Python from writing .pyc files to disk
ENV PYTHONDONTWRITEBYTECODE=1
# Prevent Python from buffering stdout/stderr (real-time logging)
ENV PYTHONUNBUFFERED=1

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    # Strip heavy transitive dependencies of policyengine-us/core that are never
    # used by niti-engine at runtime (charting, PyTables/HDF5, pytest, etc.)
    && pip uninstall -y \
        plotly \
        tables \
        blosc2 \
        ndindex \
        msgpack \
        py-cpuinfo \
        hf-xet \
        pytest \
        pluggy \
        iniconfig \
        rich \
        markdown-it-py \
        mdurl \
        openpyxl \
        et-xmlfile \
        pip

# Copy application code
COPY . .

EXPOSE 8000

# Run uvicorn server
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
