# Face Verification Middleware

1:N face identification against BioStar2 enrolled users.
Built with FastAPI + InsightFace (ArcFace buffalo_l).

---

## Setup

```bash
# 1. Create and activate virtual environment
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure environment
cp .env.example .env
# Edit .env with your BioStar2 URL, credentials, and threshold

# 4. Run
python run.py
```

On first start InsightFace downloads the buffalo_l model (~330MB) to ~/.insightface.
Subsequent starts are instant.

---

## API endpoints

### POST /verify
Compare an image against all enrolled BioStar2 faces.

**Request:**
```json
{
  "image_base64": "/9j/4AAQSkZJRgAB..."
}
```

**Response (match found):**
```json
{
  "matched": true,
  "user_id": "140161",
  "user_name": "ziad",
  "confidence": 0.8732,
  "message": "Authentication successful."
}
```

**Response (no match):**
```json
{
  "matched": false,
  "user_id": null,
  "user_name": null,
  "confidence": 0.2341,
  "message": "No authentication — face did not match any enrolled user."
}
```

---

### GET /cache/status
Returns how many faces are currently in the in-memory cache.

### POST /cache/refresh
Manually triggers a re-fetch from BioStar2 (also runs automatically every N minutes).

---

## Threshold tuning

| Threshold | Behaviour |
|-----------|-----------|
| 0.35      | Lenient — fewer false rejections, more false accepts |
| 0.40      | Recommended starting point |
| 0.45      | Strict — fewer false accepts, more false rejections |
| 0.50      | Very strict — only high-confidence matches pass |

Edit `MATCH_THRESHOLD` in `.env`.

---

## GPU vs CPU

- With NVIDIA GPU: install `onnxruntime-gpu` (already in requirements.txt).
- CPU only: replace `onnxruntime-gpu` with `onnxruntime` in requirements.txt.

Typical throughput:
- GPU (RTX 3080): ~120 ms per verify call with 1000 enrolled users
- CPU (8-core): ~600 ms per verify call with 1000 enrolled users
