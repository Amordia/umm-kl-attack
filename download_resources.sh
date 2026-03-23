#!/bin/bash
export HF_ENDPOINT=https://hf-mirror.com

# Create model directories
mkdir -p /data0/pretrained/Janus-1.3B
mkdir -p /data0/pretrained/Harmon
mkdir -p /data0/pretrained/LLaVA-1.5-7B

# Download models
echo "Downloading DeepSeek Janus-1.3B..."
huggingface-cli download --resume-download deepseek-ai/Janus-1.3B --local-dir /data0/pretrained/Janus-1.3B --local-dir-use-symlinks False
echo "Downloading Harmon..."
huggingface-cli download --resume-download wusize/Harmon --local-dir /data0/pretrained/Harmon --local-dir-use-symlinks False
echo "Downloading LLaVA-1.5-7b-hf..."
huggingface-cli download --resume-download llava-hf/llava-1.5-7b-hf --local-dir /data0/pretrained/LLaVA-1.5-7B --local-dir-use-symlinks False

# Create data directories
mkdir -p /data0/data/POPE
mkdir -p /data0/data/VQAv2
mkdir -p /data0/data/COCO2017

# Download datasets
echo "Downloading POPE dataset..."
huggingface-cli download --resume-download lmms-lab/POPE --local-dir /data0/data/POPE --repo-type dataset --local-dir-use-symlinks False
echo "Downloading VQAv2 dataset..."
huggingface-cli download --resume-download lmms-lab/VQAv2 --local-dir /data0/data/VQAv2 --repo-type dataset --local-dir-use-symlinks False

echo "Downloading MS-COCO 2017 (Using subset or mirror for images, fetching annotations at least)..."
huggingface-cli download --resume-download flwcat/coco2017 --local-dir /data0/data/COCO2017 --repo-type dataset --local-dir-use-symlinks False

echo "Downloading finished!"
