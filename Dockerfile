FROM python:3.13-slim@sha256:8ecf205d1da0963036b80808e1d91b2a92c6eb305ecf9e663b5b4934e33d0f1f
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
COPY requirements.txt .
# 실행에는 pip이 필요 없음. pip에 묶인 라이브러리의 취약점이 이미지 검사에 걸려 설치 뒤 지움
RUN pip install --no-cache-dir -r requirements.txt && pip uninstall -y pip
COPY src/ src/
USER 10001:10001
EXPOSE 8000
ENTRYPOINT ["python", "-m", "uvicorn", "venfit_agent.main:app", "--app-dir", "src", "--host", "0.0.0.0", "--port", "8000", "--timeout-graceful-shutdown", "30"]
