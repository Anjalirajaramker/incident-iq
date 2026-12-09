# Copyright The OpenTelemetry Authors
# SPDX-License-Identifier: Apache-2.0

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app
COPY controller.py /app/controller.py

USER 10001:10001
EXPOSE 8099
CMD ["python", "/app/controller.py"]
