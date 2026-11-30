cd /root/autodl-tmp/agent_rsi
echo "[$(date '+%m-%d %H:%M')] backup started"
du -sh runs archive logs
if [ ! -s manifest_2026-11-13.sha256 ]; then
  echo "[$(date '+%m-%d %H:%M')] building manifest"
  find runs archive logs -type f | sort | xargs sha256sum > manifest_2026-11-13.sha256
  sha256sum *.py *.sh *.log >> manifest_2026-11-13.sha256
fi
echo "manifest lines: $(wc -l < manifest_2026-11-13.sha256)"
if command -v pigz > /dev/null; then Z="-I pigz"; echo "compressor: pigz"; else Z="-z"; echo "compressor: gzip"; fi
echo "[$(date '+%m-%d %H:%M')] packing"
rm -f results_2026-11-13.tar.gz
tar $Z -cf results_2026-11-13.tar.gz runs archive logs *.log *.py *.sh manifest_2026-11-13.sha256 || { echo "TAR FAILED"; exit 1; }
sha256sum results_2026-11-13.tar.gz | tee results_2026-11-13.tar.gz.sha256
ls -lh results_2026-11-13.tar.gz
echo "[$(date '+%m-%d %H:%M')] backup finished"
