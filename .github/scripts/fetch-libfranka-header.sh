#!/bin/bash
# Fetches franka/rate_limiting.h of libfranka 0.15.3 (the commit of its tag) into libfranka/include and checks its hash.
set -euo pipefail
commit=09385a5a619d5445bda461b3a89a62d6fa40a59a
header=libfranka/include/franka/rate_limiting.h
mkdir -p "$(dirname "$header")"
curl -fsSL "https://raw.githubusercontent.com/frankarobotics/libfranka/$commit/include/franka/rate_limiting.h" -o "$header"
echo "89d479a9d9a8e949814182daa4d54504c81be15d806b5c7df6d4ed0cfc17cab3  $header" | sha256sum -c -
