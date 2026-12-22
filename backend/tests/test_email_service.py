import ssl
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import email_service


class FakeSMTP:
    instances = []

    def __init__(self, host, port, timeout):
        self.host = host
        self.port = port
        self.timeout = timeout
        self.started_tls = False
        self.logged_in = False
        self.sent = []
        self.sequence = ["connect"]
        FakeSMTP.instances.append(self)

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def ehlo(self):
        self.sequence.append("ehlo")
        return 250, b"ok"

    def starttls(self, context):
        self.started_tls = isinstance(context, ssl.SSLContext)
        self.sequence.append("starttls")
        return 220, b"ready"

    def login(self, username, password):
        self.logged_in = bool(username and password)
        self.sequence.append("authenticate")
        return 235, b"accepted"

    def send_message(self, message):
        self.sequence.append("send")
        self.sent.append(message)
        return {}


class FakeAuthDisconnectSMTP(FakeSMTP):
    def login(self, username, password):
        self.sequence.append("authenticate")
        raise email_service.smtplib.SMTPServerDisconnected


class FakeAuthRejectSMTP(FakeSMTP):
    def login(self, username, password):
        self.sequence.append("authenticate")
        raise email_service.smtplib.SMTPAuthenticationError(535, b"authentication rejected")


class FakeRecipientRejectSMTP(FakeSMTP):
    def send_message(self, message):
        self.sequence.append("send")
        return {"recipient@example.com": (550, b"recipient rejected")}


class EmailServiceTests(unittest.TestCase):
    def setUp(self):
        FakeSMTP.instances.clear()

    @patch.multiple(
        "email_service",
        EMAIL_PROVIDER="smtp",
        EMAIL_HOST="smtp.gmail.com",
        EMAIL_PORT=587,
        EMAIL_USERNAME="sender@example.com",
        EMAIL_PASSWORD="not-a-real-password",
        EMAIL_FROM="sender@example.com",
    )
    @patch("email_service.smtplib.SMTP", FakeSMTP)
    def test_sends_using_gmail_starttls_and_authentication(self):
        email_service.send_email(
            "recipient@example.com",
            "Test",
            "<p>Message</p>",
            "Message",
        )

        smtp = FakeSMTP.instances[0]
        self.assertEqual((smtp.host, smtp.port), ("smtp.gmail.com", 587))
        self.assertTrue(smtp.started_tls)
        self.assertTrue(smtp.logged_in)
        self.assertEqual(len(smtp.sent), 1)
        self.assertEqual(
            smtp.sequence,
            ["connect", "ehlo", "starttls", "ehlo", "authenticate", "send"],
        )

    @patch.multiple(
        "email_service",
        EMAIL_PROVIDER="smtp",
        EMAIL_HOST="smtp.gmail.com",
        EMAIL_PORT=587,
        EMAIL_USERNAME="sender@example.com",
        EMAIL_PASSWORD="",
        EMAIL_FROM="sender@example.com",
    )
    def test_reports_missing_smtp_password(self):
        with self.assertRaisesRegex(
            email_service.EmailDeliveryError,
            "EMAIL_USERNAME and EMAIL_PASSWORD",
        ):
            email_service.validate_email_settings()

    @patch.multiple(
        "email_service",
        EMAIL_PROVIDER="smtp",
        EMAIL_HOST="smtp.gmail.com",
        EMAIL_PORT=587,
        EMAIL_USERNAME="sender@example.com",
        EMAIL_PASSWORD="not-a-real-password",
        EMAIL_FROM="sender@example.com",
    )
    @patch("email_service.smtplib.SMTP", FakeAuthDisconnectSMTP)
    def test_disconnect_during_authentication_is_not_reported_as_delivery(self):
        with self.assertRaisesRegex(
            email_service.EmailDeliveryError,
            "disconnected during SMTP authentication",
        ):
            email_service.send_email(
                "recipient@example.com",
                "Test",
                "<p>Message</p>",
                "Message",
            )

    @patch.multiple(
        "email_service",
        EMAIL_PROVIDER="smtp",
        EMAIL_HOST="smtp.gmail.com",
        EMAIL_PORT=587,
        EMAIL_USERNAME="sender@example.com",
        EMAIL_PASSWORD="not-a-real-password",
        EMAIL_FROM="sender@example.com",
    )
    @patch("email_service.smtplib.SMTP", FakeAuthRejectSMTP)
    def test_authentication_response_is_distinct_from_disconnect(self):
        with self.assertRaisesRegex(
            email_service.EmailDeliveryError,
            "rejected SMTP authentication \\(response 535\\)",
        ):
            email_service.send_email(
                "recipient@example.com",
                "Test",
                "<p>Message</p>",
                "Message",
            )

    @patch.multiple(
        "email_service",
        EMAIL_PROVIDER="smtp",
        EMAIL_HOST="smtp.gmail.com",
        EMAIL_PORT=587,
        EMAIL_USERNAME="sender@example.com",
        EMAIL_PASSWORD="not-a-real-password",
        EMAIL_FROM="sender@example.com",
    )
    @patch("email_service.smtplib.SMTP", FakeRecipientRejectSMTP)
    def test_refused_recipient_is_not_reported_as_accepted(self):
        with self.assertRaisesRegex(
            email_service.EmailDeliveryError,
            "refused delivery to the recipient",
        ):
            email_service.send_email(
                "recipient@example.com",
                "Test",
                "<p>Message</p>",
                "Message",
            )

    def test_diagnostic_never_contains_credentials(self):
        diagnostic = email_service.email_configuration_diagnostic()
        self.assertNotIn("EMAIL_PASSWORD", str(diagnostic))
        if email_service.EMAIL_PASSWORD:
            self.assertNotIn(email_service.EMAIL_PASSWORD, str(diagnostic))
        self.assertIn("password_configured", diagnostic)

    def test_password_reset_template_uses_the_configured_frontend_route(self):
        reset = email_service.password_reset_email(
            "Reader",
            "http://127.0.0.1:8001/reset-password.html?token=reset-token",
        )
        self.assertIn("/reset-password.html?token=reset-token", reset[1])

    def test_templates_escape_user_supplied_html(self):
        _, reset_html, _ = email_service.password_reset_email(
            "<script>alert(1)</script>",
            "http://127.0.0.1:8001/reset-password.html?token=t",
        )
        self.assertNotIn("<script>", reset_html)


if __name__ == "__main__":
    unittest.main()
