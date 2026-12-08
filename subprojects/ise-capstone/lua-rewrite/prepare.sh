#!/bin/sh
set -eu
sha256sum -c sources.sha256
tar -xzf lua-5.4.6.tar.gz
tar -xzf lua-5.4.6-tests.tar.gz
make -C lua-5.4.6/src clean
make -C lua-5.4.6/src -j2 linux CC=clang CFLAGS='-O3 -gdwarf-4 -fno-lto -Wall -Wextra -DLUA_USE_LINUX'
lua="$(pwd)/lua-5.4.6/src/lua"
"$lua" -v
(cd lua-5.4.6-tests && "$lua" -e '_U=true' all.lua) > baseline-tests.log 2>&1
grep -F 'final OK' baseline-tests.log
for mode in string_table short_keys numeric_table parse; do
    valgrind --tool=callgrind --callgrind-out-file="profile-$mode.callgrind" \
      "$lua" workload.lua "$mode" 8000 2 > "profile-$mode.workload" 2> "profile-$mode.log"
    callgrind_annotate --threshold=85 --auto=no "profile-$mode.callgrind" > "profile-$mode.txt"
done
