FROM pytorch/pytorch:2.7.1-cuda12.8-cudnn9-devel
RUN apt-get update
RUN apt install build-essential -y
RUN apt install curl libssl-dev libcurl4-openssl-dev -y
ADD . /app
WORKDIR /app
RUN pip install fastapi uvicorn
RUN pip install -r requirements.txt
ENTRYPOINT ["sh", "-c", "uvicorn handler:app --host 0.0.0.0 --port ${PORT}"]
