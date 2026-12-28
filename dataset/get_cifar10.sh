#!/usr/bin/env bash
# Downloads CIFAR-10 (python version, about 163 MB) and unpacks it here. The code also downloads it by itself through torchvision.
set -e
cd "$(dirname "$0")"
curl -L --fail -O https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz
tar -xzf cifar-10-python.tar.gz
