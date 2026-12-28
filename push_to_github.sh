#!/usr/bin/env bash
# Run this once in the repository folder on your own computer (needs git, and being logged in to GitHub).
set -e
cd "$(dirname "$0")"
( cd literature && ./download_papers.sh )   # downloads the 4 papers
git init -b main
git add -A
git commit -m "FoML project: SimCLR vs supervised ResNet-18 on CIFAR-10"
if command -v gh >/dev/null 2>&1; then
  gh repo create sujal8290506900/foml-ssl-vs-supervised-cifar10 --public --source . --push
else
  echo "Create an empty public repository named foml-ssl-vs-supervised-cifar10 on github.com first, then run:"
  echo "  git remote add origin https://github.com/sujal8290506900/foml-ssl-vs-supervised-cifar10.git && git push -u origin main"
fi
