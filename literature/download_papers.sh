#!/usr/bin/env bash
# Downloads the four papers used in the report into this folder (run it on a computer with internet access).
set -e
cd "$(dirname "$0")"
get() { curl -L --fail -o "$1" "$2"; }
get "1_Chen2020_SimCLR.pdf"          https://arxiv.org/pdf/2002.05709
get "2_AlainBengio2016_probes.pdf"   https://arxiv.org/pdf/1610.01644
get "3_Kornblith2019_CKA.pdf"        https://arxiv.org/pdf/1905.00414
get "4_Grigg2021_SSL_vs_supervised.pdf" https://arxiv.org/pdf/2110.00528
ls -la *.pdf
