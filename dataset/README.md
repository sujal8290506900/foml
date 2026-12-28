# Dataset: CIFAR-10

60,000 colour images of 32×32 pixels in 10 classes (50,000 for training, 10,000 for testing). Source: Alex Krizhevsky, *Learning multiple layers of features from tiny images*, 2009, https://www.cs.toronto.edu/~kriz/cifar.html

The dataset is not stored in this repository because of its size. Either run `./get_cifar10.sh` in this folder, or just run the code, which downloads it automatically through torchvision.

The label subsets used in the study (1, 5, 10, 20, 50, 80 and 100 % of the labels, three seeds, class-balanced and nested) are created by the code from the seed, so nothing else needs to be stored.
