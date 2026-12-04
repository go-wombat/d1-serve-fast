#!/bin/sh
# Package the local Linux x86-64 release binary and its runtime dependencies.
set -eu
cd "$(dirname "$0")"
bin=target/release/d1-text
export LD_LIBRARY_PATH="${CUDA_LIB:?Set CUDA_LIB to the CUDA 13 library directory}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
root=$tmp/rootfs
lib=$root/usr/lib/x86_64-linux-gnu
mkdir -p "$lib" "$root"/usr/local/bin "$root"/lib64 "$root"/sbin "$root"/etc/ld.so.conf.d "$root"/tmp
chmod 1777 "$root/tmp"
cp "$bin" "$root/usr/local/bin/"
cp -L /lib64/ld-linux-x86-64.so.2 "$root/lib64/"
ln -s usr/lib "$root/lib"
ldd "$bin" > "$tmp/libs"
if grep 'not found' "$tmp/libs"; then exit 1; fi
awk '$2 == "=>" {print $1, $3}' "$tmp/libs" | while read -r name path; do
    cp -L "$path" "$lib/$name"
done
# The NVIDIA container runtime injects the host driver at startup.
if [ -x /sbin/ldconfig.real ]; then
    cp /sbin/ldconfig.real "$root/sbin/ldconfig"
else
    cp -L /sbin/ldconfig "$root/sbin/ldconfig"
fi
printf '%s\n' /usr/lib/x86_64-linux-gnu /usr/lib64 /usr/local/nvidia/lib64 'include /etc/ld.so.conf.d/*.conf' > "$root/etc/ld.so.conf"
"$root/sbin/ldconfig" -r "$root"
cp Dockerfile.native "$tmp/Dockerfile"
docker build --provenance=false -t "${D1_IMAGE:-wombat/d1-serve-fast:current}" "$tmp"
