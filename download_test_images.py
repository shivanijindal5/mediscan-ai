#!/usr/bin/env python3
"""
Automated Dataset Downloader for Out-of-Distribution (OOD) / Classification Validation
Downloads real, public-domain / CC-licensed images from Wikimedia Commons into:
  - real_chest/        (20 real chest X-rays)
  - other_radiographs/ (10 non-chest radiographs: hand, knee, spine, skull X-rays & CT slices)
  - non_medical/       (10 natural photographs, including black-and-white images)
"""

import os
import time
import urllib.request
import urllib.parse
import json

HEADERS = {
    "User-Agent": "MedicalImageDatasetBuilder/1.0 (https://commons.wikimedia.org; research-script)"
}

def fetch_commons_category_images(category: str, limit: int = 25, allowed_exts=(".jpg", ".jpeg", ".png")):
    """Queries the MediaWiki API for file URLs in a given Wikimedia Commons category."""
    base_url = "https://commons.wikimedia.org/w/api.php"
    params = {
        "action": "query",
        "generator": "categorymembers",
        "gcmtitle": f"Category:{category}",
        "gcmtype": "file",
        "gcmlimit": str(min(limit * 3, 100)),
        "prop": "imageinfo",
        "iiprop": "url|size",
        "iiurlwidth": "1024",  # Download a clean, fast 1024px wide version (or original if smaller)
        "format": "json"
    }
    url = f"{base_url}?{urllib.parse.urlencode(params)}"
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    pages = data.get("query", {}).get("pages", {})
    results = []
    for page_id, page_data in pages.items():
        title = page_data.get("title", "")
        if not title.lower().endswith(allowed_exts):
            continue
        imageinfo = page_data.get("imageinfo", [])
        if not imageinfo:
            continue
        info = imageinfo[0]
        # Prefer thumburl (1024px) for fast download, fallback to full url
        img_url = info.get("thumburl") or info.get("url")
        if img_url:
            clean_name = title.replace("File:", "").replace(" ", "_")
            results.append((clean_name, img_url))
        if len(results) >= limit:
            break
    return results

def download_files(file_list, target_dir):
    os.makedirs(target_dir, exist_ok=True)
    downloaded = 0
    for idx, (filename, url) in enumerate(file_list, 1):
        # Ensure clean extension
        ext = os.path.splitext(filename)[1].lower()
        if ext not in (".jpg", ".jpeg", ".png"):
            ext = ".jpg"
        safe_name = f"{idx:02d}_{os.path.splitext(filename)[0][:50]}{ext}"
        dest_path = os.path.join(target_dir, safe_name)
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=30) as resp, open(dest_path, "wb") as out:
                out.write(resp.read())
            print(f"  [OK] {dest_path}")
            downloaded += 1
            time.sleep(0.3)  # Polite rate limiting for Wikimedia Commons
        except Exception as e:
            print(f"  [SKIP] {filename}: {e}")
    return downloaded

def main():
    print("1. Fetching 20 real chest X-rays for real_chest/ ...")
    chest_files = fetch_commons_category_images("Chest_radiographs", limit=20)
    download_files(chest_files, "real_chest")

    print("\n2. Fetching 10 non-chest radiographs & CT slices for other_radiographs/ ...")
    other_rad_files = []
    other_rad_files.extend(fetch_commons_category_images("X-rays_of_the_hand", limit=2))
    other_rad_files.extend(fetch_commons_category_images("X-rays_of_the_knee", limit=2))
    other_rad_files.extend(fetch_commons_category_images("X-rays_of_the_spine", limit=2))
    other_rad_files.extend(fetch_commons_category_images("X-rays_of_the_skull", limit=2))
    other_rad_files.extend(fetch_commons_category_images("Computed_tomography_images_of_Mikael_Häggström's_brain", limit=2))
    download_files(other_rad_files[:10], "other_radiographs")

    print("\n3. Fetching 10 non-medical photos (including B&W) for non_medical/ ...")
    non_med_files = []
    non_med_files.extend(fetch_commons_category_images("Black_and_white_photographs_of_nature", limit=5))
    non_med_files.extend(fetch_commons_category_images("Quality_images_of_landscapes", limit=5))
    download_files(non_med_files[:10], "non_medical")

    print("\nDone! Directory structure is ready.")

if __name__ == "__main__":
    main()
