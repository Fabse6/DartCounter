#!/bin/sh
# Kamera-Stream auf dem Raspberry Pi einrichten und beim Booten automatisch starten.
#   cd pi && sudo ./install.sh
set -e
DIR="$(cd "$(dirname "$0")" && pwd)"
USER_NAME="${SUDO_USER:-$(id -un)}"

if ! python3 -c "import picamera2" 2>/dev/null; then
    apt-get install -y python3-picamera2
fi

sed -e "s#__DIR__#$DIR#g" -e "s#__USER__#$USER_NAME#g" "$DIR/dartcam-stream.service" \
    > /etc/systemd/system/dartcam-stream.service
systemctl daemon-reload
systemctl enable --now dartcam-stream
sleep 3
systemctl --no-pager --lines=3 status dartcam-stream || true
echo
echo "Stream: http://$(hostname -I | awk '{print $1}'):8090/stream.mjpg"
