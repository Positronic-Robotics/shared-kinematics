#!/bin/bash
# Installs Eigen and the packages it is given. Some ubuntu-26.04 runners have an empty ubuntu.sources
# (actions/runner-images#15501): on such a runner this writes the Ubuntu archive sources first. Remove that part when
# the issue is fixed. On some runners the Microsoft package source answers 403, and apt-get update then fails; Eigen
# comes from the Ubuntu archive, so this removes that source first.
set -euo pipefail
sources=/etc/apt/sources.list.d/ubuntu.sources
if [ -e "$sources" ] && [ ! -s "$sources" ]; then
  codename=$(. /etc/os-release && echo "$VERSION_CODENAME")
  echo "$sources is empty; writing the Ubuntu archive sources for $codename"
  sudo tee "$sources" > /dev/null <<SOURCES
Types: deb
URIs: http://archive.ubuntu.com/ubuntu
Suites: $codename $codename-updates $codename-backports
Components: main restricted universe multiverse
Signed-By: /usr/share/keyrings/ubuntu-archive-keyring.gpg

Types: deb
URIs: http://security.ubuntu.com/ubuntu
Suites: $codename-security
Components: main restricted universe multiverse
Signed-By: /usr/share/keyrings/ubuntu-archive-keyring.gpg
SOURCES
fi
for list in /etc/apt/sources.list.d/*; do
  if [ -f "$list" ] && grep -q packages.microsoft.com "$list"; then
    echo "removing the Microsoft package source $list"
    sudo rm -f "$list"
  fi
done
sudo apt-get update
sudo apt-get install -y libeigen3-dev "$@"
