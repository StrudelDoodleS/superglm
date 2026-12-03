#!/bin/sh
# Refresh the intersphinx inventories that docs/conf.py reads; a failed download keeps the old copy.
set -eu
cd "$(dirname "$0")"
while read -r name url; do
  curl -sSfL --max-time 60 -o "$name-objects.inv.part" "$url/objects.inv"
  mv "$name-objects.inv.part" "$name-objects.inv"
done <<'EOF'
python https://docs.python.org/3
numpy https://numpy.org/doc/stable
scipy https://docs.scipy.org/doc/scipy
pandas https://pandas.pydata.org/docs
sklearn https://scikit-learn.org/stable
matplotlib https://matplotlib.org/stable
EOF
