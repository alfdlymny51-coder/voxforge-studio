#!/usr/bin/env bash
set -euo pipefail

if [ ! -f .env ] && [ -f .env.example ]; then
  cp .env.example .env
  echo "Created .env from .env.example"
fi

if command -v nvidia-smi >/dev/null 2>&1; then
  echo "NVIDIA GPU detected -> launching GPU stack"
  docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d --build
else
  echo "No GPU detected -> launching CPU stack"
  docker compose up -d --build
fi

echo "VoxForge Studio is running:"
echo "  Frontend: http://localhost:3000"
echo "  Backend API: http://localhost:8000/docs"
