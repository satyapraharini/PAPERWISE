import html as html_module
import ssl
import smtplib
from email.message import EmailMessage

from dotenv import dotenv_values

from settings import (
    BACKEND_DIR,
    EMAIL_FROM,
    EMAIL_HOST,
    EMAIL_PASSWORD,
    EMAIL_PORT,
    EMAIL_PROVIDER,
    EMAIL_USERNAME,
)


class EmailDeliveryError(Exception):
    pass


def validate_email_settings() -> None:
    if EMAIL_PROVIDER != "smtp":
        raise EmailDeliveryError(
            "EMAIL_PROVIDER must be smtp for the configured Gmail SMTP service."
        )
    if EMAIL_HOST.lower() != "smtp.gmail.com":
        raise EmailDeliveryError(
            "Gmail SMTP requires EMAIL_HOST=smtp.gmail.com in backend/.env."
        )
    if EMAIL_PORT != 587:
        raise EmailDeliveryError(
            "Gmail SMTP requires EMAIL_PORT=587 for STARTTLS."
        )
    if not EMAIL_USERNAME or not EMAIL_PASSWORD:
        raise EmailDeliveryError(
            "Set EMAIL_USERNAME and EMAIL_PASSWORD (a Gmail app password) in backend/.env."
        )
    if not EMAIL_FROM:
        raise EmailDeliveryError("Set EMAIL_FROM to your Gmail sender address in backend/.env.")


def email_configuration_diagnostic() -> dict[str, object]:
    env_values = dotenv_values(BACKEND_DIR / ".env")
    file_username = str(env_values.get("EMAIL_USERNAME") or "").strip()
    file_password = "".join(str(env_values.get("EMAIL_PASSWORD") or "").split())
    return {
        "provider": EMAIL_PROVIDER,
        "host": EMAIL_HOST,
        "port": EMAIL_PORT,
        "starttls_required": EMAIL_PORT == 587,
        "env_file_exists": (BACKEND_DIR / ".env").is_file(),
        "username_in_env_file": bool(file_username),
        "password_in_env_file": bool(file_password),
        "username_loaded_from_env_file": bool(file_username) and EMAIL_USERNAME == file_username,
        "password_loaded_from_env_file": bool(file_password) and EMAIL_PASSWORD == file_password,
        "username_configured": bool(EMAIL_USERNAME),
        "password_configured": bool(EMAIL_PASSWORD),
        "sender_configured": bool(EMAIL_FROM),
        "sender_matches_username": bool(
            EMAIL_USERNAME and EMAIL_FROM and EMAIL_USERNAME.casefold() == EMAIL_FROM.casefold()
        ),
    }


def send_email(to_email: str, subject: str, html_body: str, text_body: str) -> None:
    validate_email_settings()

    message = EmailMessage()
    message["Subject"] = subject
    message["From"] = EMAIL_FROM
    message["To"] = to_email
    message.set_content(text_body)
    message.add_alternative(html_body, subtype="html")

    stage = "connect"
    try:
        with smtplib.SMTP("smtp.gmail.com", 587, timeout=20) as smtp:
            stage = "EHLO before STARTTLS"
            code, _ = smtp.ehlo()
            if code != 250:
                raise EmailDeliveryError(
                    f"Gmail rejected {stage} (response {code})."
                )
            stage = "STARTTLS negotiation"
            code, _ = smtp.starttls(context=ssl.create_default_context())
            if code != 220:
                raise EmailDeliveryError(
                    f"Gmail rejected {stage} (response {code})."
                )
            stage = "EHLO after STARTTLS"
            code, _ = smtp.ehlo()
            if code != 250:
                raise EmailDeliveryError(
                    f"Gmail rejected {stage} (response {code})."
                )
            stage = "authentication"
            code, _ = smtp.login(EMAIL_USERNAME, EMAIL_PASSWORD)
            if code != 235:
                raise EmailDeliveryError(
                    f"Gmail did not confirm {stage} (response {code})."
                )
            stage = "message submission"
            refused = smtp.send_message(message)
            if refused:
                raise EmailDeliveryError(
                    "Gmail refused delivery to the recipient. Check the recipient address and Gmail sending limits."
                )
    except EmailDeliveryError:
        raise
    except smtplib.SMTPAuthenticationError as error:
        raise EmailDeliveryError(
            f"Gmail rejected SMTP authentication (response {error.smtp_code}). "
            "Check EMAIL_USERNAME, Google 2-Step Verification, and the 16-character Gmail App Password."
        ) from error
    except smtplib.SMTPRecipientsRefused as error:
        raise EmailDeliveryError(
            "Gmail refused the recipient address. Check the address and Gmail sending limits."
        ) from error
    except smtplib.SMTPServerDisconnected as error:
        if stage == "authentication":
            detail = (
                "Gmail disconnected during SMTP authentication without returning an "
                "authentication response. Confirm EMAIL_USERNAME and the Gmail App "
                "Password, enable 2-Step Verification, and remove spaces from the "
                "16-character App Password. Check Google account security alerts."
            )
        else:
            detail = f"Gmail disconnected during {stage}. Check network access and try again."
        raise EmailDeliveryError(detail) from error
    except smtplib.SMTPConnectError as error:
        raise EmailDeliveryError(
            f"Could not establish the Gmail SMTP connection (response {error.smtp_code})."
        ) from error
    except smtplib.SMTPHeloError as error:
        raise EmailDeliveryError(
            f"Gmail rejected the {stage} command (response {error.smtp_code})."
        ) from error
    except smtplib.SMTPNotSupportedError as error:
        raise EmailDeliveryError(
            f"Gmail does not support the requested SMTP operation at {stage}."
        ) from error
    except smtplib.SMTPResponseException as error:
        raise EmailDeliveryError(
            f"Gmail rejected {stage} (response {error.smtp_code})."
        ) from error
    except (smtplib.SMTPException, OSError, TimeoutError) as error:
        raise EmailDeliveryError(
            f"Gmail SMTP {stage} failed ({type(error).__name__}). "
            "Check network access, Gmail settings, and sender configuration."
        ) from error


def password_reset_email(name: str, reset_url: str) -> tuple[str, str, str]:
    safe_name = html_module.escape(name)
    safe_url = html_module.escape(reset_url, quote=True)
    subject = "Reset your Paperwise password"
    text = (
        f"Hi {name},\n\n"
        "Reset your Paperwise password by opening this link:\n"
        f"{reset_url}\n\n"
        "This link expires in 15 minutes. If you did not request it, ignore this email."
    )
    html = f"""
    <div style="font-family:Arial,sans-serif;max-width:560px;margin:auto;color:#1e293b">
      <h1 style="color:#15803d">Reset your Paperwise password</h1>
      <p>Hi {safe_name},</p>
      <p>Use the secure link below. It expires in 15 minutes and can be used once.</p>
      <p><a href="{safe_url}" style="display:inline-block;padding:12px 18px;background:#15803d;color:#fff;text-decoration:none;border-radius:8px">Reset password</a></p>
      <p style="color:#64748b;font-size:14px">If you did not request this, ignore this email.</p>
    </div>
    """
    return subject, html, text
