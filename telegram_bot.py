"""
Telegram Face Verification Bot
Supports both photo and video verification.
"""

import base64
import logging
import httpx

from telegram import Update, ReplyKeyboardMarkup, KeyboardButton
from telegram.ext import Application, CommandHandler, MessageHandler, filters, ContextTypes
from app.config import settings

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "👋 *Face Verification Bot*\n\n"
        "Choose how to verify:\n\n"
        "📸 *Photo* — fast, standard check\n"
        "🎥 *Video* — secure, active liveness\n"
        "_(video cannot be fooled by a photo on a screen)_\n\n"
        "Just send a photo or video directly — no commands needed.",
        parse_mode="Markdown"
    )


async def handle_photo(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Photo → /verify (passive liveness)"""
    await update.message.reply_text("🔍 Checking photo... please wait.")

    try:
        photo = update.message.photo[-1]
        file = await context.bot.get_file(photo.file_id)
        photo_bytes = await file.download_as_bytearray()
        image_b64 = base64.b64encode(photo_bytes).decode("utf-8")

        async with httpx.AsyncClient(timeout=60) as client:
            resp = await client.post(
                f"{settings.MIDDLEWARE_URL}/verify",
                json={"image_base64": image_b64}
            )
            resp.raise_for_status()
            result = resp.json()

        await update.message.reply_text(
            _build_photo_reply(result),
            parse_mode="Markdown"
        )

    except httpx.ConnectError:
        await update.message.reply_text("⚠️ Cannot connect to verification server.")
    except Exception as e:
        logger.error(f"Photo error: {e}")
        await update.message.reply_text("❌ Something went wrong. Please try again.")


async def handle_video(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Video → /verify-video (active liveness)"""
    await update.message.reply_text(
        "🎥 Analyzing video for liveness...\n"
        "_(this may take 5-10 seconds)_",
        parse_mode="Markdown"
    )

    try:
        # Get video file
        video = update.message.video or update.message.video_note
        if video is None:
            await update.message.reply_text("❌ Could not read video. Please try again.")
            return

        # Check video duration
        duration = getattr(video, "duration", 0)
        if duration > 10:
            await update.message.reply_text(
                "⚠️ Video too long — please send a *2-4 second* video.",
                parse_mode="Markdown"
            )
            return

        file = await context.bot.get_file(video.file_id)
        video_bytes = await file.download_as_bytearray()
        video_b64 = base64.b64encode(video_bytes).decode("utf-8")

        async with httpx.AsyncClient(timeout=120) as client:
            resp = await client.post(
                f"{settings.MIDDLEWARE_URL}/verify-video",
                json={"video_base64": video_b64}
            )
            resp.raise_for_status()
            result = resp.json()

        await update.message.reply_text(
            _build_video_reply(result),
            parse_mode="Markdown"
        )

    except httpx.ConnectError:
        await update.message.reply_text("⚠️ Cannot connect to verification server.")
    except Exception as e:
        logger.error(f"Video error: {e}")
        await update.message.reply_text("❌ Something went wrong. Please try again.")


async def handle_text(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "📸 Send a *photo* for standard verification\n"
        "🎥 Send a *video* (2-4 sec) for secure liveness verification",
        parse_mode="Markdown"
    )


def _build_photo_reply(result: dict) -> str:
    message = result.get("message", "")
    liveness = result.get("liveness")
    liveness_str = f"{liveness * 100:.1f}%" if liveness is not None else "N/A"

    if "Spoof" in message or "spoof" in message:
        return (
            f"🚨 *Spoof Detected!*\n\n"
            f"This appears to be a fake photo or screen.\n"
            f"🛡️ Liveness score: {liveness_str}\n\n"
            f"❌ Authentication rejected.\n\n"
            f"💡 _Tip: Try sending a video for more secure verification._"
        )
    elif result.get("matched"):
        confidence = result.get("confidence", 0) * 100
        return (
            f"✅ *Match Found!*\n\n"
            f"👤 Name: *{result.get('user_name', 'Unknown')}*\n"
            f"🆔 User ID: `{result.get('user_id', '')}`\n"
            f"📊 Confidence: *{confidence:.1f}%*\n"
            f"🛡️ Liveness: {liveness_str}\n\n"
            f"✔️ Authentication successful."
        )
    else:
        confidence = result.get("confidence", 0) * 100
        return (
            f"🚫 *No Match Found*\n\n"
            f"This person is not enrolled in the system.\n"
            f"📊 Best score: {confidence:.1f}%\n"
            f"🛡️ Liveness: {liveness_str}\n\n"
            f"❌ Authentication failed."
        )


def _build_video_reply(result: dict) -> str:
    liveness_passed = result.get("liveness_passed", False)
    liveness_msg = result.get("liveness_message", "")

    if not liveness_passed:
        return (
            f"🚨 *Liveness Check Failed!*\n\n"
            f"_{liveness_msg}_\n\n"
            f"❌ Authentication rejected.\n\n"
            f"💡 *Tips for a good video:*\n"
            f"• Record 2-4 seconds\n"
            f"• Blink naturally\n"
            f"• Move your head slightly\n"
            f"• Make sure your face is well lit"
        )
    elif result.get("matched"):
        confidence = result.get("confidence", 0) * 100
        return (
            f"✅ *Liveness + Match Confirmed!*\n\n"
            f"👤 Name: *{result.get('user_name', 'Unknown')}*\n"
            f"🆔 User ID: `{result.get('user_id', '')}`\n"
            f"📊 Confidence: *{confidence:.1f}%*\n"
            f"🛡️ Liveness: ✓ Real person confirmed\n\n"
            f"✔️ Authentication successful."
        )
    else:
        confidence = result.get("confidence", 0) * 100
        return (
            f"⚠️ *Liveness Passed — No Match*\n\n"
            f"Real person confirmed ✓\n"
            f"But this person is not enrolled in the system.\n"
            f"📊 Best score: {confidence:.1f}%\n\n"
            f"❌ Authentication failed."
        )


def main():
    token = getattr(settings, "TELEGRAM_BOT_TOKEN", None)
    if not token:
        print("❌ TELEGRAM_BOT_TOKEN not set in .env file")
        return

    print("🤖 Starting Telegram Face Verification Bot...")
    print(f"🌐 Middleware: {settings.MIDDLEWARE_URL}")
    print("📸 Photo  → /verify (passive liveness)")
    print("🎥 Video  → /verify-video (active liveness)")
    print("✅ Bot running — press Ctrl+C to stop\n")

    app = Application.builder().token(token).build()
    app.add_handler(CommandHandler("start", start))
    app.add_handler(MessageHandler(filters.PHOTO, handle_photo))
    app.add_handler(MessageHandler(filters.VIDEO | filters.VIDEO_NOTE, handle_video))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_text))
    app.run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    main()
