"""
test_verify.py
--------------
Quick test — send any photo to the face verification API.

Usage:
    python test_verify.py photo.jpg
    python test_verify.py photo.jpg --url http://localhost:8000
    python test_verify.py photo.jpg --url http://192.168.1.50:8000
"""

import argparse
import base64
import json
import sys
from pathlib import Path

import httpx


def test_verify(image_path: str, api_url: str) -> None:
    path = Path(image_path)

    if not path.exists():
        print(f"❌  File not found: {image_path}")
        sys.exit(1)

    if path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
        print(f"⚠️  Unsupported format: {path.suffix}  (use JPG or PNG)")
        sys.exit(1)

    # Read and encode image
    image_b64 = base64.b64encode(path.read_bytes()).decode("utf-8")
    print(f"\n📸  Image   : {path.name}  ({path.stat().st_size // 1024} KB)")
    print(f"🌐  API URL : {api_url}/verify")
    print("-" * 50)

    try:
        response = httpx.post(
            f"{api_url}/verify",
            json={"image_base64": image_b64},
            timeout=60,
        )
        response.raise_for_status()
        result = response.json()

    except httpx.ConnectError:
        print(f"❌  Cannot connect to {api_url}")
        print("    Is the middleware running?  →  python run.py")
        sys.exit(1)
    except httpx.HTTPStatusError as e:
        print(f"❌  API error {e.response.status_code}: {e.response.text}")
        sys.exit(1)

    # Pretty print result
    matched = result.get("matched", False)
    confidence = result.get("confidence")
    user_id = result.get("user_id")
    user_name = result.get("user_name")
    message = result.get("message", "")

    if matched:
        print(f"✅  MATCH FOUND")
        print(f"    User ID    : {user_id}")
        print(f"    User Name  : {user_name}")
        print(f"    Confidence : {confidence:.4f}  ({confidence*100:.1f}%)")
        print(f"    Message    : {message}")
    else:
        print(f"🚫  NO MATCH")
        print(f"    Best score : {confidence:.4f}  ({confidence*100:.1f}%  — below threshold)")
        print(f"    Message    : {message}")

    print("-" * 50)
    print("Full response:")
    print(json.dumps(result, indent=2))


def check_cache(api_url: str) -> None:
    """Show how many faces are currently cached."""
    try:
        resp = httpx.get(f"{api_url}/cache/status", timeout=10)
        resp.raise_for_status()
        data = resp.json()
        print(f"\n📦  Cache status: {data['enrolled_faces']} face(s) from {len(data['users'])} user(s)")
        for u in data["users"]:
            print(f"    • {u['user_id']}  {u['name']}  ({u['face_count']} face(s))")
    except Exception as e:
        print(f"⚠️  Could not fetch cache status: {e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test face verification API with a local photo.")
    parser.add_argument("image", help="Path to image file (JPG or PNG)")
    parser.add_argument("--url", default="http://localhost:8000", help="API base URL (default: http://localhost:8000)")
    parser.add_argument("--cache", action="store_true", help="Show cache status before verifying")
    args = parser.parse_args()

    if args.cache:
        check_cache(args.url)

    test_verify(args.image, args.url)
