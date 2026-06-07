FROM coady/pylucene:latest
WORKDIR /app
COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-cache-dir -e .
ENV PYTHONUNBUFFERED=1
