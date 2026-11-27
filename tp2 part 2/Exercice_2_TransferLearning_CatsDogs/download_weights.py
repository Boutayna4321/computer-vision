import os
import sys
import urllib.request
import time
import ssl

CACHE_DIR = os.path.join(os.path.expanduser("~"), ".cache", "torch", "hub", "checkpoints")
os.makedirs(CACHE_DIR, exist_ok=True)

MODELS = {
    "efficientnet_b0_rwightman-7f5810bc.pth": {
        "url": "https://download.pytorch.org/models/efficientnet_b0_rwightman-7f5810bc.pth",
        "expected_mb": 20,
    },
    "mobilenet_v2-7ebf99e0.pth": {
        "url": "https://download.pytorch.org/models/mobilenet_v2-7ebf99e0.pth",
        "expected_mb": 14,
    },
    "resnet50-11ad3fa6.pth": {
        "url": "https://download.pytorch.org/models/resnet50-11ad3fa6.pth",
        "expected_mb": 97,
    },
    "vgg16_bn-6c64b313.pth": {
        "url": "https://download.pytorch.org/models/vgg16_bn-6c64b313.pth",
        "expected_mb": 528,
    },
}

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
}

def download_with_progress(url, dest):
    req = urllib.request.Request(url, headers=HEADERS)
    ctx = ssl.create_default_context()
    with urllib.request.urlopen(req, context=ctx) as response:
        total = int(response.headers.get("Content-Length", 0))
        downloaded = 0
        block_size = 1024 * 1024  # 1MB chunks
        start = time.time()
        with open(dest, "wb") as f:
            while True:
                chunk = response.read(block_size)
                if not chunk:
                    break
                f.write(chunk)
                downloaded += len(chunk)
                elapsed = time.time() - start
                speed = downloaded / elapsed / 1024 if elapsed > 0 else 0
                pct = (downloaded * 100 // total) if total > 0 else 0
                sys.stdout.write(f"\r  {pct:3d}%  {downloaded/(1024*1024):.1f}/{total/(1024*1024):.1f} MB  ({speed:.0f} KB/s)")
                sys.stdout.flush()
    print()
    return downloaded

for name, info in MODELS.items():
    dest = os.path.join(CACHE_DIR, name)
    size_mb = info["expected_mb"]
    if os.path.exists(dest) and os.path.getsize(dest) > size_mb * 0.95 * 1024 * 1024:
        actual = os.path.getsize(dest) / (1024*1024)
        print(f"[OK] {name} ({actual:.1f} MB) - skip")
        continue
    if os.path.exists(dest):
        os.remove(dest)
    print(f"[DL] {name} (~{size_mb} MB expected) ...")
    t0 = time.time()
    try:
        downloaded = download_with_progress(info["url"], dest)
        elapsed = time.time() - t0
        actual_mb = downloaded / (1024*1024)
        print(f"     {actual_mb:.1f} MB in {elapsed:.0f}s")
        if actual_mb < size_mb * 0.9:
            print(f"     WARNING: expected {size_mb} MB, got {actual_mb:.1f} MB - might be incomplete")
    except Exception as e:
        print(f"     FAILED: {e}")
        if os.path.exists(dest):
            os.remove(dest)

print("\nFinal check:")
for f in os.listdir(CACHE_DIR):
    fp = os.path.join(CACHE_DIR, f)
    print(f"  {f}  ({os.path.getsize(fp)/(1024*1024):.1f} MB)")
