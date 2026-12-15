FROM ubuntu:24.04@sha256:168a88cc61bdd95c8f871e3903d4e0a525e340c2b28a70dadd6d1503ecc7c391

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_THREAD_LIMIT=1 \
    PIP_BREAK_SYSTEM_PACKAGES=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        python3 python3-pip ca-certificates curl \
        tesseract-ocr=5.3.4-1build5 \
        tesseract-ocr-vie=1:4.1.0-2 \
        tesseract-ocr-eng=1:4.1.0-2 \
        liblept5=1.82.0-3build4 \
    && rm -rf /var/lib/apt/lists/*

RUN pip3 install --no-cache-dir PyMuPDF==1.28.0 Pillow==12.2.0 pytesseract==0.3.13 \
        rapidfuzz==3.14.3 numpy==2.3.5

WORKDIR /work
