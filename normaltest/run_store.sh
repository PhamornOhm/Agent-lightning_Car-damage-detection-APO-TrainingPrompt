#!/bin/bash
# =====================================================
# Agent Lightning - Store Server Launcher
# =====================================================
# รัน LightningStore server บน port 4747
# เป็น central hub ที่เชื่อม Algorithm และ Runner
# =====================================================

cd "$(dirname "$0")"
source venv/bin/activate

echo "Starting LightningStore Server..."
echo "URL: http://localhost:4747"
echo "Press Ctrl+C to stop"
echo ""

agl store
