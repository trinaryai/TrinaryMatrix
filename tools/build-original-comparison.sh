#!/bin/bash
# Run from the checkout root. The original source can also be supplied as $2.
set -euo pipefail
out=${1:?supply a new build directory}
mkdir "$out"
if [[ $# == 2 ]]; then
    cp "$2" "$out/original.rs"
else
    git show f98d58b34487692df6e5761d5dd5b989c6c02d6a:src/lib.rs > "$out/original.rs"
fi
test "$(shasum -a 256 < "$out/original.rs" | cut -d' ' -f1)" = 889a6413ddef1e0a689ed46ea39293e47ab25ed680a9889d05b8c118db942336
flags=(--edition 2021 -C opt-level=3 -C target-cpu=native -C codegen-units=1)
rustc "${flags[@]}" --crate-type=rlib --crate-name pristine "$out/original.rs" -o "$out/libpristine.rlib"
rustc "${flags[@]}" --crate-type=rlib --crate-name trinarymatrix src/lib.rs -o "$out/libtrinarymatrix.rlib"
rustc "${flags[@]}" --cfg trinary_pristine --extern pristine="$out/libpristine.rlib" \
    --extern trinarymatrix="$out/libtrinarymatrix.rlib" examples/compare.rs -o "$out/compare"
