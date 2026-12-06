#!/usr/bin/env bash
# Downloads the two public datasets used in the experiments.
# ChaosNLI goes to ../data/chaosnli and the CIFAR-10N label file
# goes to data/ inside this folder.
set -e

mkdir -p ../data/chaosnli data

if [ ! -d ../data/chaosnli/chaosNLI_v1.0 ]; then
    echo "downloading ChaosNLI data"
    curl -sL -o ../data/chaosnli/chaosNLI_v1.0.zip \
        "https://www.dropbox.com/s/h4j7dqszmpt2679/chaosNLI_v1.0.zip?dl=1"
    echo "8ba7a6632aeb3a642d66d1a3693fa36e1cc1f30ed23228dc1804ea8c5f9bfa70  ../data/chaosnli/chaosNLI_v1.0.zip" | shasum -a 256 -c -
    unzip -q -o ../data/chaosnli/chaosNLI_v1.0.zip -d ../data/chaosnli
    rm -rf ../data/chaosnli/__MACOSX
fi

if [ ! -d ../data/chaosnli/model_predictions ]; then
    echo "downloading ChaosNLI model predictions"
    curl -sL -o ../data/chaosnli/model_predictions.zip \
        "https://www.dropbox.com/s/qy7uk6ajm5x6dl6/model_predictions.zip?dl=1"
    echo "6cd6ffae5a65eb9508a80e4f756766dd47b22b8dc09b3bab11613e6be7e27c29  ../data/chaosnli/model_predictions.zip" | shasum -a 256 -c -
    unzip -q -o ../data/chaosnli/model_predictions.zip -d ../data/chaosnli
    rm -rf ../data/chaosnli/__MACOSX
fi

if [ ! -f data/CIFAR-10_human.pt ]; then
    echo "downloading CIFAR-10N labels"
    curl -sL -o data/CIFAR-10_human.pt \
        "https://github.com/UCSC-REAL/cifar-10-100n/raw/main/data/CIFAR-10_human.pt"
    echo "873e69c39cb9b5e97fb6bae2d60bb59b38a5cbc31d2b868f7903dcb2b9dd2310  data/CIFAR-10_human.pt" | shasum -a 256 -c -
fi

echo "done"
