# BioStar2 Event Monitor

Real-time authentication event monitoring for BioStar2 (FaceStation F2).
Captures access events and delivers full user details via Webhook, REST API, or WebSocket.

---

## What It Does

```
FaceStation F2 Device
        ↓
Person scans face → Authentication success
        ↓
Event monitor catches it (every 3 seconds)
        ↓
Fetches full user details from BioStar2
        ↓
Delivers to your system via:
  ├── Webhook  → POST to any URL
  ├── REST API → poll /latest-event
  └── WebSocket → real-time stream
```

---

## Architecture

```
┌─────────────────────┐     polls every 3s     ┌──────────────────────┐
│   FaceStation F2    │ ──────────────────────► │  BioStar2 Server     │
│   (Biometric Device)│                         │  /api/events/search  │
└─────────────────────┘                         └──────────────────────┘
                                                          │
                                                          │ auth event
                                                          ▼
                                                ┌──────────────────────┐
                                                │  Event Monitor       │
                                                │  (event_monitor.py)  │
                                                └──────────────────────┘
                                                          │
                                              ┌───────────┼───────────┐
                                              ▼           ▼           ▼
                                          Webhook      REST API   WebSocket
                                          POST →       /events    /ws
                                          your URL     /latest    real-time
```

---

## Two Servers

| Server | Port | Purpose |
|--------|------|---------|
| Face Verification API | 8000 | Send photo → get who it is |
| Event Monitor Server | 8001 | Catch real-time auth events |

---

## Setup

### 1 — Create and activate virtual environment
```bash
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # Linux/Mac
```

### 2 — Install dependencies
```bash
pip install -r requirements.txt
```

### 3 — Configure environment
```bash
cp .env.example .env
# Edit .env with your BioStar2 credentials and settings
```

### 4 — Run Face Verification Server (Port 8000)
```bash
python run.py
```

### 5 — Run Event Monitor Server (Port 8001)
```bash
python run_event_server.py
```

---

## Configuration (.env)

```env
# BioStar2 Server
BIOSTAR2_URL=https://192.168.1.100:443
BIOSTAR2_USER=admin
BIOSTAR2_PASSWORD=your_password
BIOSTAR2_VERIFY_SSL=false

# Device to monitor (leave empty for ALL devices)
BIOSTAR2_DEVICE_ID=543665967

# How often to check for new events (seconds)
EVENT_POLL_INTERVAL=3

# Where to deliver events (leave empty to disable webhook)
CLIENT_WEBHOOK_URL=https://your-system.com/webhook

# Face matching sensitivity
MATCH_THRESHOLD=0.40

# Server ports
PORT=8000
EVENT_SERVER_PORT=8001

# Telegram bot (optional)
TELEGRAM_BOT_TOKEN=
MIDDLEWARE_URL=http://localhost:8000
```

---

## API Endpoints

### Event Monitor Server (Port 8001)

#### GET /latest-event
Returns the most recent authentication event.

**Response (event found):**
```json
{
  "event": {
    "event_id": "12345",
    "timestamp": "2026-05-14T12:00:00.000Z",
    "device_name": "FaceStation F2 - Main Entrance",
    "door": "Main Door",
    "user": {
      "user_id": "140161",
      "name": "Ziad Abuziad",
      "email": "ziad@company.com",
      "department": "IT",
      "title": "Integration Developer"
    }
  }
}
```

**Response (no events yet):**
```json
{
  "event": null,
  "message": "No auth events yet."
}
```

---

#### GET /events?limit=20
Returns recent authentication events.

```json
{
  "count": 5,
  "events": [...]
}
```

---

#### GET /status
Returns server and monitor status.

```json
{
  "monitor": "running",
  "total_auth_events": 42,
  "websocket_clients": 2,
  "webhook_url": "https://your-system.com/webhook",
  "poll_interval": "every 3 seconds",
  "biostar2_url": "https://192.168.1.100:443"
}
```

---

#### WebSocket /ws
Connect for real-time event streaming.

```javascript
const ws = new WebSocket('ws://localhost:8001/ws');
ws.onmessage = (event) => {
    const data = JSON.parse(event.data);
    console.log('Auth event:', data.user.name);
};
```

---

### Face Verification API (Port 8000)

#### POST /verify
Send a photo and get back who the person is.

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
  "user_name": "Ziad Abuziad",
  "confidence": 0.8732,
  "liveness": 0.91,
  "message": "Authentication successful."
}
```

---

## Auth Success Event Codes

| Code | Description |
|------|-------------|
| 4867 | FaceStation F2 Authentication Success |
| 20736 | Access Granted |
| 20737 | Access Granted (exit) |
| 20480 | Authentication Success |
| 20481 | Authentication Success (exit) |

---

## Liveness Detection

Two layers of anti-spoofing:

| Method | Description |
|--------|-------------|
| Passive (photo) | Texture analysis, frequency check, sharpness |
| Active (video) | Blink detection, head movement, optical flow |

---

## Tech Stack

![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=flat&logo=fastapi&logoColor=white)
![WebSocket](https://img.shields.io/badge/WebSocket-010101?style=flat&logo=socket.io&logoColor=white)
![InsightFace](https://img.shields.io/badge/InsightFace-ArcFace-blue?style=flat)
![BioStar2](https://img.shields.io/badge/BioStar2-Suprema-red?style=flat)

- **FastAPI** — REST API + WebSocket server
- **InsightFace (ArcFace)** — Face recognition
- **httpx** — Async BioStar2 API client
- **APScheduler** — Cache auto-refresh
- **OpenCV** — Image processing + liveness

---

## Author

**Ziad Abuziad** — Integration Developer
📧 engziadriad@gmail.com
🔗 [LinkedIn](https://linkedin.com/in/ziad-abuziad-465513318)
🐙 [GitHub](https://github.com/ZiadR-Abuziad)
