# Build officiel openEMS 0.37 + CSXCAD, sans interface graphique.
# Le contexte de build est le répertoire validation/ (voir docker-compose.yaml).
FROM ubuntu:24.04

ARG OPENEMS_VERSION=v0.37.0
ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
        git ca-certificates python3 python3-venv python3-pip python3-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt
RUN git clone --recursive --branch ${OPENEMS_VERSION} \
        https://github.com/thliebig/openEMS-Project.git /opt/openEMS-Project \
    && python3 -m venv /opt/openEMS/venv \
    && . /opt/openEMS/venv/bin/activate \
    && cd /opt/openEMS-Project \
    && ./update_openEMS.sh /opt/openEMS --python --disable-GUI --njobs=2

COPY requirements-modal.txt /tmp/requirements-modal.txt
RUN /opt/openEMS/venv/bin/pip install --no-cache-dir -r /tmp/requirements-modal.txt

ENV CSXCAD_INSTALL_PATH=/opt/openEMS \
    OPENEMS_INSTALL_PATH=/opt/openEMS \
    PATH=/opt/openEMS/venv/bin:${PATH} \
    PYTHONPATH=/workspace/src \
    PYTHONDONTWRITEBYTECODE=1 \
    OPENBLAS_NUM_THREADS=1 \
    OMP_NUM_THREADS=2

WORKDIR /workspace
# Le code src/ est monté en lecture seule par docker-compose à l'exécution.
COPY . /workspace/validation

CMD ["python", "validation/run_benchmark.py"]
