# ---- Build stage ----
FROM ubuntu:24.04 AS build

RUN apt-get update && apt-get install -y \
    build-essential cmake \
    libpqxx-dev libcurl4-openssl-dev nlohmann-json3-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY src/http_utils.h src/llm_utils.h src/chunking.h src/server.cpp src/
COPY docker/httplib.h src/

RUN g++ -std=c++20 -O2 \
    -I src \
    src/server.cpp \
    -o /app/server \
    -lpqxx -lpq -lcurl

# ---- Runtime stage ----
FROM ubuntu:24.04

RUN apt-get update && apt-get install -y \
    libpqxx-dev libcurl4 poppler-utils \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY --from=build /app/server /app/server
COPY corpus /app/corpus

EXPOSE 8090
CMD ["/app/server"]