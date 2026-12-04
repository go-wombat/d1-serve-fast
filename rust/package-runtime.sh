#!/bin/sh
set -eu
bin=target/release/d1-text
root=$1
libs=$(mktemp)
trap 'rm -f "$libs"' EXIT
lib=$root/usr/lib/x86_64-linux-gnu
mkdir -p "$lib" "$root"/usr/local/bin "$root"/lib64 "$root"/sbin "$root"/etc/ld.so.conf.d "$root"/tmp
chmod 1777 "$root/tmp"
cp "$bin" "$root/usr/local/bin/"
cp -L /lib64/ld-linux-x86-64.so.2 "$root/lib64/"
ln -s usr/lib "$root/lib"
cp "$(command -v ffmpeg)" "$(command -v ffprobe)" "$root/usr/local/bin/"
ldd "$bin" "$root/usr/local/bin/ffmpeg" "$root/usr/local/bin/ffprobe" > "$libs"
if grep 'not found' "$libs"; then exit 1; fi
awk '$2 == "=>" {print $1, $3}' "$libs" | while read -r name path; do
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
