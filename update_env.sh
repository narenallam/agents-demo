#!/bin/bash

# Update .env file script

echo "Updating .env file with llama3.1:8b model..."

cat > .env <<EOF
# Ollama Configuration
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=llama3.1:8b
EOF

echo "✅ .env file updated!"
echo "Current configuration:"
cat .env
