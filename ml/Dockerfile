# 학습·테스트·서빙 공용 환경 (Windows Smart App Control이 sklearn 확장 모듈을 막아서 Linux 컨테이너 사용)
# build: docker build -t fds-ml -f ml/Dockerfile backend
# run:   docker run --rm --gpus all -v "<repo>:/work" -v "<DataSet>:/data" -w /work fds-ml <cmd>
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt kagglehub imbalanced-learn pytest httpx
