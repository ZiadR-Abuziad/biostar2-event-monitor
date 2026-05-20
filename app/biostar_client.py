"""
BioStar2 REST API client.

BioStar2 uses a custom header 'bs-session-id' for authentication.
After login, we extract this from the response headers and attach
it to every subsequent request.
"""

import logging
import httpx
from app.config import settings

logger = logging.getLogger(__name__)


class BioStar2Client:
    def __init__(self):
        self._client = httpx.AsyncClient(
            base_url=settings.BIOSTAR2_URL,
            verify=settings.BIOSTAR2_VERIFY_SSL,
            timeout=30,
            follow_redirects=True,
        )
        self._session_id = None
        self._logged_in = False

    def _auth_headers(self) -> dict:
        """Return the bs-session-id header for authenticated requests."""
        if self._session_id:
            return {"bs-session-id": self._session_id}
        return {}

    async def login(self) -> None:
        resp = await self._client.post(
            "/api/login",
            json={
                "User": {
                    "login_id": settings.BIOSTAR2_USER,
                    "password": settings.BIOSTAR2_PASSWORD,
                }
            },
        )
        resp.raise_for_status()

        # BioStar2 returns the session token in the response headers
        self._session_id = resp.headers.get("bs-session-id")

        # Also check response body for session id (some versions put it there)
        if not self._session_id:
            body = resp.json()
            self._session_id = (
                body.get("bs-session-id")
                or body.get("User", {}).get("bs-session-id")
            )

        logger.info(f"BioStar2 login successful. Session ID: {'found' if self._session_id else 'NOT FOUND - check BioStar2 version'}")
        logger.debug(f"Response headers: {dict(resp.headers)}")
        self._logged_in = True

    async def logout(self) -> None:
        if self._logged_in:
            try:
                await self._client.post("/api/logout", headers=self._auth_headers())
            except Exception:
                pass
            self._logged_in = False
            self._session_id = None
        await self._client.aclose()

    async def get_all_users(self) -> list[dict]:
        if not self._logged_in:
            await self.login()

        # Step 1: get all user IDs with visual faces
        all_user_ids = []
        offset = 0
        limit = 100

        while True:
            resp = await self._client.get(
                "/api/users",
                params={"limit": limit, "offset": offset},
                headers=self._auth_headers(),
            )
            resp.raise_for_status()

            rows = resp.json().get("UserCollection", {}).get("rows", [])
            if not rows:
                break

            for user in rows:
                uid = str(user.get("user_id", "")).strip()
                if uid and int(user.get("visual_face_count", 0)) > 0:
                    all_user_ids.append(uid)

            if len(rows) < limit:
                break
            offset += limit

        logger.info(f"Found {len(all_user_ids)} users with visual faces — fetching individual records...")

        # Step 2: fetch each user individually to get face image
        users_with_faces = []

        for uid in all_user_ids:
            try:
                resp = await self._client.get(
                    f"/api/users/{uid}",
                    headers=self._auth_headers(),
                )
                resp.raise_for_status()
                user_data = resp.json().get("User", {})

                for img_b64 in self._extract_visual_faces(user_data):
                    users_with_faces.append({
                        "user_id": uid,
                        "user_name": user_data.get("name", ""),
                        "normalized_image": img_b64,
                    })

            except Exception as e:
                logger.warning(f"Could not fetch user {uid}: {e} — skipping.")
                continue

        logger.info(f"Cache built: {len(users_with_faces)} face records from {len(all_user_ids)} users.")
        return users_with_faces

    @staticmethod
    def _extract_visual_faces(user: dict) -> list[str]:
        images = []
        for vf in user.get("credentials", {}).get("visualFaces", []):
            img = vf.get("template_ex_normalized_image", "")
            if img:
                images.append(img)
        return images
